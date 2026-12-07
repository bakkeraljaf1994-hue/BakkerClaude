#!/usr/bin/env bash
# الفانوس تحت الماء — render + encode pipeline.
#   ./render_shot.sh preview   -> 720p preview  (8 samples)  -> drowned_heirs_lantern_preview720.mp4
#   ./render_shot.sh final     -> 1080p final   (16 samples) -> drowned_heirs_lantern.mp4 (+ test stills 24/84/168)
#   ./render_shot.sh encode-only <frames_dir> <out.mp4>
# BLENDER_PY: a Python with the `bpy` module (pip install bpy==5.3.0), or set BLENDER=/path/to/blender.
set -euo pipefail
cd "$(dirname "$0")"
WORK="${WORK:-./renders}"

run_build() {  # args passed to build_scene.py
  if [[ -n "${BLENDER:-}" ]]; then "$BLENDER" -b -P build_scene.py -- "$@"
  else "${BLENDER_PY:-python3}" build_scene.py "$@"; fi
}

encode() {  # frames_dir out.mp4 [WxH]
  local dir="$1" out="$2" scale="${3:-}"
  local vf="format=yuv420p"; [[ -n "$scale" ]] && vf="scale=${scale}:flags=lanczos,format=yuv420p"
  local audio=()
  if [[ -f drowned_heirs_ambience.wav ]]; then audio=(-i drowned_heirs_ambience.wav -c:a aac -b:a 192k); fi
  ffmpeg -y -loglevel error -framerate 24 -i "$dir/frame_%04d.png" "${audio[@]:0:2}" \
    -vf "$vf" -c:v libx264 -preset slow -crf 17 -profile:v high -r 24 -frames:v 192 \
    "${audio[@]:2}" -movflags +faststart "$out"
  ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate,nb_frames -of compact "$out"
}

"${BLENDER_PY:-python3}" make_audio.py drowned_heirs_ambience.wav || echo "audio skipped (video does not depend on it)"

case "${1:-final}" in
  preview)
    run_build --no-save --anim --res 1280x720 --samples 8 --out "$WORK/preview720"
    encode "$WORK/preview720" drowned_heirs_lantern_preview720.mp4 ;;
  final)
    run_build --check --frames 24,84,168 --res 1920x1080 --samples 16 --out "$WORK/stills"
    run_build --no-save --anim --res 1920x1080 --samples 16 --out "$WORK/final1080"
    encode "$WORK/final1080" drowned_heirs_lantern.mp4 ;;
  encode-only)
    encode "$2" "$3" ;;
esac
