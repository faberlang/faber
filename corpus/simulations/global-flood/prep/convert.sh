#!/bin/sh
# Mosaic the 288 NOAA ETOPO 2022 15 arc-second ice-surface tiles into one
# global raw binary32 grid, the input of the Faber terrain prep.
#
# usage: prep/convert.sh TILE_DIR OUT_DIR [XOFF YOFF XSIZE YSIZE]
#
#   TILE_DIR  the ETOPO_2022_v1_15s_*_surface.tif tiles (all 288)
#   OUT_DIR   receives etopo15s.vrt, etopo15s.f32 and etopo15s.json
#   XOFF ...  optional source window in pixels (a small test cut)
#
# etopo15s.f32 is little-endian binary32, rows north to south, 86400 columns
# (180 W to 180 E) by 43200 rows (90 N to 90 S), ~14.9 GB for the full globe.
# Heights are metres above EGM2008 (sea level), as in the tiles. This step
# only mosaics and changes format: no reprojection, so GDAL applies no
# vertical datum shift (a gdalwarp step would need -novshift). All terrain
# math (cell means, face sills and openings) happens in Faber.
set -eu
TILES="${1:?usage: convert.sh TILE_DIR OUT_DIR [XOFF YOFF XSIZE YSIZE]}"
OUT="${2:?usage: convert.sh TILE_DIR OUT_DIR [XOFF YOFF XSIZE YSIZE]}"
shift 2
mkdir -p "$OUT"
count=$(ls "$TILES"/ETOPO_2022_v1_15s_*_surface.tif | wc -l | tr -d ' ')
[ "$count" = "288" ] || { echo "convert.sh: expected 288 tiles, found $count" >&2; exit 65; }
gdalbuildvrt -q "$OUT/etopo15s.vrt" "$TILES"/ETOPO_2022_v1_15s_*_surface.tif
WIN=""
if [ $# -eq 4 ]; then WIN="-srcwin $1 $2 $3 $4"; fi
# shellcheck disable=SC2086
gdal_translate -q -of ENVI -ot Float32 $WIN "$OUT/etopo15s.vrt" "$OUT/etopo15s.f32"
size=$(gdalinfo "$OUT/etopo15s.f32" | sed -n 's/^Size is \([0-9]*\), \([0-9]*\)$/\1 \2/p')
origin=$(gdalinfo "$OUT/etopo15s.f32" | sed -n 's/^Origin = (\(.*\))$/\1/p')
pixel=$(gdalinfo "$OUT/etopo15s.f32" | sed -n 's/^Pixel Size = (\(.*\))$/\1/p')
cols=${size% *}
rows=${size#* }
cat > "$OUT/etopo15s.json" <<JSON
{"source": "NOAA ETOPO 2022 v1 15s surface (EGM2008 heights)", "encoding": "f32le",
 "cols": $cols, "rows": $rows, "origin_lon_lat": [$origin], "pixel_deg": [$pixel]}
JSON
echo "convert.sh: $cols x $rows -> $OUT/etopo15s.f32"
