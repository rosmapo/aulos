#!/usr/bin/env bash

set -euo pipefail

DIR="${1:-.}"

if ! command -v magick >/dev/null 2>&1; then
    echo "Chyba: ImageMagick (magick) nie je nainštalovaný."
    exit 1
fi

shopt -s nocaseglob

find "$DIR" -maxdepth 1 -type f \
    \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
    -print0 |
while IFS= read -r -d '' FILE; do

    BASENAME="${FILE%.*}"
    OUTPUT="${BASENAME}.jpg"

    # Ak už je obrázok správny, preskočíme ho
    if [[ "$FILE" == "$OUTPUT" ]]; then
        DIMENSIONS=$(magick identify -format '%wx%h' "$FILE" 2>/dev/null || true)

        if [[ "$DIMENSIONS" == "256x256" ]]; then
            echo "Preskočené: $FILE"
            continue
        fi
    fi

    # Ochrana pred prepísaním existujúceho súboru
    if [[ "$FILE" != "$OUTPUT" && -e "$OUTPUT" ]]; then
        echo "Konflikt názvu, preskakujem: $FILE"
        continue
    fi

    # Zistíme veľkosť obrázka
    SIZE=$(magick identify -format '%[fx:min(w,h)]' "$FILE")
    DIMENSIONS=$(magick identify -format '%wx%h' "$FILE")

    # Portrait = horná časť, landscape = stred
    if (( $(magick identify -format '%w' "$FILE") < \
           $(magick identify -format '%h' "$FILE") )); then
        GRAVITY="North"
    else
        GRAVITY="Center"
    fi

    TEMP="${BASENAME}.tmp.jpg"

    echo "Spracovávam: $FILE ($DIMENSIONS)"

    # Orezať na štvorec, zmeniť veľkosť a uložiť ako JPG
    magick "$FILE" \
        -auto-orient \
        -background white \
        -alpha remove \
        -alpha off \
        -gravity "$GRAVITY" \
        -crop "${SIZE}x${SIZE}+0+0" \
        +repage \
        -resize 256x256 \
        -strip \
        -quality 90 \
        "$TEMP"

    # Nahradiť pôvodný súbor / vytvoriť JPG
    mv -f "$TEMP" "$OUTPUT"

    # Ak to bol PNG alebo WebP, odstránime pôvodný
    if [[ "$FILE" != "$OUTPUT" ]]; then
        rm -- "$FILE"
    fi

    echo "Hotovo: $OUTPUT"

done

echo
echo "Spracovanie dokončené."