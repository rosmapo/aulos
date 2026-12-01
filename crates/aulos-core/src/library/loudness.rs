//! Loudness measurement after ITU-R BS.1770 / EBU R128, for ReplayGain 2.0.
//!
//! A file is decoded once; the K-weighted energy of every 400 ms block (a
//! block every 100 ms) and the sample peak are kept. The integrated
//! loudness, the gating and the album pooling are computed from those
//! blocks, so an album's loudness is that of its tracks played as one.

use std::fs::File;
use std::path::Path;

/// The level ReplayGain 2.0 normalises to, in LUFS.
pub const REFERENCE_LUFS: f64 = -18.0;

/// Blocks quieter than this are silence and never count (absolute gate).
const ABSOLUTE_GATE_LUFS: f64 = -70.0;
/// Blocks this far below the loudness of the rest are left out (relative gate).
const RELATIVE_GATE_LU: f64 = -10.0;

/// One biquad stage (transposed direct form II).
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// The two K-weighting stages for `rate` Hz: a high shelf (head model) and
/// a high-pass (RLB weighting).
fn k_weighting(rate: f64) -> [Biquad; 2] {
    let pi = std::f64::consts::PI;
    let (gain_db, q, fc) = (
        3.999_843_853_97,
        0.707_175_236_955_419_3,
        1_681.974_450_955_531_9,
    );
    let k = (pi * fc / rate).tan();
    let vh = 10f64.powf(gain_db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    let (q, fc) = (0.500_327_037_325_395_3, 38.135_470_876_139_82);
    let k = (pi * fc / rate).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad {
        b: [1.0, -2.0, 1.0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    [shelf, high_pass]
}

/// The weight of each channel in the loudness sum.
fn channel_weights(channels: usize) -> Vec<f64> {
    match channels {
        // L R C LFE Ls Rs: the low-frequency channel is left out, the
        // surround channels count 1.41.
        6 => vec![1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
        n => vec![1.0; n],
    }
}

/// What measuring a file leaves: the K-weighted block energies and the peak.
#[derive(Debug, Clone, Default)]
pub struct FileLoudness {
    /// Mean-square energy of each 400 ms block, one every 100 ms.
    pub blocks: Vec<f64>,
    /// The largest absolute sample value (1.0 is full scale).
    pub peak: f32,
}

impl FileLoudness {
    /// The gated integrated loudness of the file, in LUFS.
    #[must_use]
    pub fn lufs(&self) -> Option<f64> {
        integrated_lufs([self.blocks.as_slice()])
    }
}

/// Feeds interleaved samples in; [`Self::finish`] gives the measurement.
pub struct Meter {
    channels: usize,
    weights: Vec<f64>,
    filters: Vec<[Biquad; 2]>,
    /// Frames in a 100 ms step.
    step: usize,
    frames_in_step: usize,
    step_energy: f64,
    recent: std::collections::VecDeque<f64>,
    blocks: Vec<f64>,
    peak: f32,
}

impl Meter {
    #[must_use]
    pub fn new(rate: u32, channels: usize) -> Self {
        let step = ((f64::from(rate) / 10.0).round() as usize).max(1);
        Self {
            channels,
            weights: channel_weights(channels),
            filters: vec![k_weighting(f64::from(rate)); channels],
            step,
            frames_in_step: 0,
            step_energy: 0.0,
            recent: std::collections::VecDeque::with_capacity(4),
            blocks: Vec::new(),
            peak: 0.0,
        }
    }

    /// Adds interleaved samples (whole frames).
    pub fn push(&mut self, samples: &[f32]) {
        for frame in samples.chunks_exact(self.channels) {
            for (c, &sample) in frame.iter().enumerate() {
                self.peak = self.peak.max(sample.abs());
                let weight = self.weights[c];
                let [shelf, high_pass] = &mut self.filters[c];
                let y = high_pass.process(shelf.process(f64::from(sample)));
                self.step_energy += weight * y * y;
            }
            self.frames_in_step += 1;
            if self.frames_in_step == self.step {
                self.close_step();
            }
        }
    }

    fn close_step(&mut self) {
        if self.recent.len() == 4 {
            self.recent.pop_front();
        }
        self.recent.push_back(self.step_energy);
        self.step_energy = 0.0;
        self.frames_in_step = 0;
        if self.recent.len() == 4 {
            let total: f64 = self.recent.iter().sum();
            self.blocks.push(total / (4 * self.step) as f64);
        }
    }

    #[must_use]
    pub fn finish(self) -> FileLoudness {
        FileLoudness {
            blocks: self.blocks,
            peak: self.peak,
        }
    }
}

fn block_lufs(energy: f64) -> f64 {
    -0.691 + 10.0 * energy.log10()
}

/// The gated integrated loudness (LUFS) of the blocks of one or more files
/// taken together. `None` when everything is silent.
#[must_use]
pub fn integrated_lufs<'a>(parts: impl IntoIterator<Item = &'a [f64]>) -> Option<f64> {
    let blocks: Vec<f64> = parts
        .into_iter()
        .flatten()
        .copied()
        .filter(|&e| e > 0.0 && block_lufs(e) > ABSOLUTE_GATE_LUFS)
        .collect();
    if blocks.is_empty() {
        return None;
    }
    let mean = |blocks: &[f64]| blocks.iter().sum::<f64>() / blocks.len() as f64;
    let relative_gate = block_lufs(mean(&blocks)) + RELATIVE_GATE_LU;
    let kept: Vec<f64> = blocks
        .into_iter()
        .filter(|&e| block_lufs(e) > relative_gate)
        .collect();
    (!kept.is_empty()).then(|| block_lufs(mean(&kept)))
}

/// The ReplayGain value for a loudness: how much to change the level to
/// reach `target_lufs`.
#[must_use]
pub fn gain_db(lufs: f64, target_lufs: f64) -> f64 {
    target_lufs - lufs
}

/// A gain as ReplayGain tags write it ("-6.54 dB").
#[must_use]
pub fn format_gain(gain_db: f64) -> String {
    format!("{gain_db:+.2} dB")
}

/// A peak as ReplayGain tags write it ("0.988525").
#[must_use]
pub fn format_peak(peak: f32) -> String {
    format!("{peak:.6}")
}

/// Decodes `path` and measures it. Blocking. `cancelled` is polled between
/// packets; a cancelled measurement returns an error.
pub fn measure_file(path: &Path, cancelled: impl Fn() -> bool) -> Result<FileLoudness, String> {
    use symphonia::core::codecs::CodecParameters;
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = File::open(path).map_err(|e| e.to_string())?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut reader = playcore::format::probe()
        .probe(
            &Default::default(),
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| e.to_string())?;
    let track = reader
        .default_track(TrackType::Audio)
        .ok_or_else(|| "no audio track".to_owned())?;
    let track_id = track.id;
    let Some(CodecParameters::Audio(params)) = track.codec_params.as_ref() else {
        return Err("no audio track".to_owned());
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| e.to_string())?;

    let mut meter: Option<Meter> = None;
    let mut buffer: Vec<f32> = Vec::new();
    loop {
        if cancelled() {
            return Err("cancelled".to_owned());
        }
        let packet = match reader.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) | Err(_) => break,
        };
        if packet.track_id != track_id {
            continue;
        }
        let Ok(decoded) = decoder.decode(&packet) else {
            continue;
        };
        if decoded.frames() == 0 {
            continue;
        }
        let meter = meter.get_or_insert_with(|| {
            Meter::new(decoded.spec().rate(), decoded.spec().channels().count())
        });
        decoded.copy_to_vec_interleaved(&mut buffer);
        meter.push(&buffer);
    }
    meter
        .map(Meter::finish)
        .ok_or_else(|| "nothing to measure".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, channels: usize, amplitude: f32, secs: u32) -> Vec<f32> {
        (0..rate * secs)
            .flat_map(|i| {
                let t = i as f32 / rate as f32;
                let s = amplitude * (2.0 * std::f32::consts::PI * 997.0 * t).sin();
                std::iter::repeat_n(s, channels)
            })
            .collect()
    }

    fn measure(rate: u32, channels: usize, amplitude: f32) -> FileLoudness {
        let mut meter = Meter::new(rate, channels);
        meter.push(&sine(rate, channels, amplitude, 5));
        meter.finish()
    }

    #[test]
    fn a_full_scale_stereo_sine_is_about_minus_0_7_lufs() {
        for rate in [44_100, 48_000] {
            let lufs = measure(rate, 2, 1.0).lufs().unwrap();
            assert!((lufs + 0.69).abs() < 0.15, "{rate}: {lufs}");
        }
    }

    #[test]
    fn halving_the_amplitude_lowers_the_loudness_by_6_db() {
        let loud = measure(44_100, 2, 1.0).lufs().unwrap();
        let quiet = measure(44_100, 2, 0.5).lufs().unwrap();
        assert!((loud - quiet - 6.02).abs() < 0.05, "{loud} {quiet}");
    }

    #[test]
    fn the_peak_is_the_largest_sample() {
        let loudness = measure(44_100, 2, 0.5);
        assert!((loudness.peak - 0.5).abs() < 0.01);
    }

    #[test]
    fn silence_has_no_loudness() {
        let mut meter = Meter::new(44_100, 2);
        meter.push(&vec![0.0; 44_100 * 2 * 2]);
        assert!(meter.finish().lufs().is_none());
    }

    #[test]
    fn a_quiet_passage_is_gated_out() {
        let mut loud = measure(44_100, 2, 0.5);
        let alone = loud.lufs().unwrap();
        // The same music with a very quiet stretch (> 10 LU lower) added.
        let quiet = measure(44_100, 2, 0.02);
        loud.blocks.extend(quiet.blocks);
        assert!((loud.lufs().unwrap() - alone).abs() < 0.05);
    }

    #[test]
    fn the_album_loudness_pools_the_blocks_of_its_tracks() {
        let a = measure(44_100, 2, 0.5);
        let b = measure(44_100, 2, 0.4);
        let pooled = integrated_lufs([a.blocks.as_slice(), b.blocks.as_slice()]).unwrap();
        let (la, lb) = (a.lufs().unwrap(), b.lufs().unwrap());
        assert!(pooled < la && pooled > lb, "{la} {pooled} {lb}");
    }

    #[test]
    fn gains_are_written_with_a_sign_and_two_decimals() {
        assert_eq!(format_gain(gain_db(-12.0, REFERENCE_LUFS)), "-6.00 dB");
        assert_eq!(format_gain(2.5), "+2.50 dB");
        assert_eq!(format_peak(0.988_525_4), "0.988525");
    }
}
