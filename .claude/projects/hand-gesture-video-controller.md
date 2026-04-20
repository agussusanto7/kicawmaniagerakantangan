---
name: hand-gesture-video-controller
description: Program deteksi gerakan tangan via webcam — memutar video saat tangan bergerak
type: project
---

## TUJUAN
Mendeteksi gerakan tangan via webcam secara real-time. Jika tangan bergerak (mengibas/melambaikan), video popup muncul dan diputar. Jika tangan diam atau tidak terdeteksi, video menghilang.

## TEKNOLOGI
- Python 3.x
- OpenCV (cv2)
- MediaPipe Hands (21 landmark)
- Threading (webcam + video concurrently)
- NumPy

## FITUR UTAMA
- Class HandGestureVideoController dengan threading
- Deteksi gerakan via wrist landmark distance
- Video popup (640x360, loop) muncul/hilang otomatis
- Overlay status di webcam feed
- Indikator warna (hijau = bergerak, merah = diam/tidak ada)
- Error handling untuk webcam, video file, MediaPipe init

## KONFIGURASI
- VIDEO_PATH = "path/ke/video.mp4"
- MOVEMENT_THRESHOLD = 15 pixel
- STILL_TIMEOUT = 1.5 detik
- NO_HAND_TIMEOUT = 2.0 detik
- WEBCAM_INDEX = 0
- DETECTION_CONFIDENCE = 0.7
