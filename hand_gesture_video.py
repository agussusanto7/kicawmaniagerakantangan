# =============================================================================
# HAND GESTURE VIDEO CONTROLLER
# Program: Deteksi gerakan tangan via webcam → popup video otomatis
# =============================================================================
# Dependency:
#   pip install opencv-python mediapipe numpy
# =============================================================================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_v"] = "2"  # Kurangi log MediaPipe

import cv2
import numpy as np
import threading
import time
import sys
import vlc

# =============================================================================
# KONFIGURASI - Ubah nilai di bawah ini sesuai kebutuhan
# =============================================================================
VIDEO_PATH = "kicawmania.mp4"              # Path ke file video
VIDEO_WIDTH = 640                  
# Lebar window video popup
VIDEO_HEIGHT = 480                          # Tinggi window video popup
MOVEMENT_THRESHOLD = 15                    # Piksel, sensitivitas gerakan
STILL_TIMEOUT = 0.3                        # Detik, durasi diam sebelum video menghilang
NO_HAND_TIMEOUT = 0.3                     # Detik, durasi tanpa tangan sebelum video menghilang
WEBCAM_INDEX = 0                          # Index kamera (0 = kamera default)
DETECTION_CONFIDENCE = 0.7                # Akurasi deteksi tangan (0.0 - 1.0)

# =============================================================================
# INISIALISASI MEDIAPIPE (API baru v0.10+)
# =============================================================================
import mediapipe
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerResult

# Buat landmarker satu kali di main thread
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=lambda result, image, timestamp: None  # placeholder
)


class HandGestureVideoController:
    """
    Kelas utama untuk mendeteksi gerakan tangan dan mengontrol video popup.
    Menggunakan threading agar webcam dan video berjalan bersamaan tanpa lag.
    """

    def __init__(self):
        # Variabel status
        self.is_moving = False
        self.video_playing = False
        self.fps = 0.0

        # Tracking dua tangan secara independen
        # prev_wrist[0] = tangan di mulut (diam/statis)
        # prev_wrist[1] = tangan goyang (aktif/bergerak)
        self.prev_wrist = [None, None]
        self.movement_start_time = None
        self.no_hand_start_time = None
        self._last_hand_count = 0

        # Variabel threading dan control
        self.running = False
        self.lock = threading.Lock()

        # Callback result holder
        self.latest_result = None
        self.result_event = threading.Event()

        def on_result(result: HandLandmarkerResult, image, timestamp):
            self.latest_result = result
            self.result_event.set()

        options.result_callback = on_result
        self.landmarker = HandLandmarker.create_from_options(options)
        print("[INFO] HandLandmarker berhasil diinisialisasi.")

        # Inisialisasi webcam
        self.cap = None
        self._init_webcam()

        # Inisialisasi video player
        self.video_cap = None
        self.vlc_instance = None
        self.vlc_player = None
        self._init_video()

        # FPS tracking
        self.fps_counter = 0
        self.fps_time = time.time()

        print("[INFO] HandGestureVideoController berhasil diinisialisasi.")

    def _init_webcam(self):
        """Inisialisasi webcam dengan error handling."""
        self.cap = cv2.VideoCapture(WEBCAM_INDEX)
        if not self.cap.isOpened():
            print(f"[ERROR] Webcam tidak ditemukan (index={WEBCAM_INDEX}).")
            sys.exit(1)
        print(f"[INFO] Webcam index {WEBCAM_INDEX} berhasil dibuka.")

    def _init_video(self):
        """Inisialisasi video player: CV2 untuk video + VLC untuk audio."""
        # CV2 VideoCapture untuk video (bisa di-show/hide)
        self.video_cap = cv2.VideoCapture(VIDEO_PATH)
        if not self.video_cap.isOpened():
            print(f"[ERROR] File video tidak ditemukan: {VIDEO_PATH}")
            sys.exit(1)

        # VLC instance untuk audio saja (tanpa window video VLC)
        self.vlc_instance = vlc.Instance("--no-video")
        self.vlc_player = self.vlc_instance.media_player_new()
        media = self.vlc_instance.media_new(VIDEO_PATH)
        self.vlc_player.set_media(media)

        video_fps = self.video_cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            video_fps = 30
        self._frame_delay = 1.0 / video_fps
        print(f"[INFO] Video berhasil dimuat: {VIDEO_PATH}")

    def detect_movement(self, hand_landmarks_list):
        """
        Hitung pergerakan masing-masing tangan berdasarkan wrist landmark.
        - hand_landmarks_list: list of hand landmarks (bisa 0, 1, atau 2 tangan)
        Returns:
            float: total jarak pergerakan (dari semua tangan yang bergerak)
        """
        if not hand_landmarks_list:
            return 0.0

        width = 640
        if self.cap is not None and self.cap.isOpened():
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        total_distance = 0.0

        with self.lock:
            for idx, landmarks in enumerate(hand_landmarks_list):
                wrist = landmarks[0]
                x, y = wrist.x, wrist.y

                if self.prev_wrist[idx] is None:
                    self.prev_wrist[idx] = (x, y)
                    continue

                dx = x - self.prev_wrist[idx][0]
                dy = y - self.prev_wrist[idx][1]
                distance = np.sqrt(dx * dx + dy * dy)
                distance_px = distance * width
                total_distance += distance_px

                self.prev_wrist[idx] = (x, y)

        return total_distance

    def update_video_state(self, movement_distance, hand_count):
        """
        Update status video berdasarkan jumlah tangan terdeteksi.
        Logika:
        - 2 tangan terdeteksi → VIDEO MUNCUL
        - Kurang dari 2 tangan selama > NO_HAND_TIMEOUT → VIDEO HILANG
        - Tidak ada syarat gerakan (movement) lagi
        """
        current_time = time.time()

        with self.lock:
            if hand_count >= 2:
                self.no_hand_start_time = None
                self.video_playing = True
            else:
                if self.no_hand_start_time is None:
                    self.no_hand_start_time = current_time

                no_hand_duration = current_time - self.no_hand_start_time
                if no_hand_duration > NO_HAND_TIMEOUT:
                    self.video_playing = False

    def draw_hand_landmarks(self, frame, result: HandLandmarkerResult):
        """Gambar landmark semua tangan yang terdeteksi."""
        if not result or not result.hand_landmarks:
            return frame

        from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
        from mediapipe.tasks.python.vision import HandLandmarksConnections

        for landmarks in result.hand_landmarks:
            annotated = mp_drawing.draw_landmarks(
                frame,
                landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1)
            )
        return annotated if annotated is not None else frame

    def draw_status_overlay(self, frame, hand_count):
        """Gambar overlay status di frame webcam."""
        h, w = frame.shape[:2]

        with self.lock:
            move_status = "" if self.is_moving else ""
            video_status = "" if self.video_playing else ""
            current_fps = self.fps

        if hand_count >= 2:
            hand_status = f" "
        elif hand_count == 1:
            hand_status = ""
        else:
            hand_status = ""

        indicator_color = (0, 255, 0) if self.video_playing else (0, 0, 255)

        cv2.rectangle(frame, (10, 10), (35, 35), indicator_color, -1)
        cv2.rectangle(frame, (0, 0), (w, 90), (0, 0, 0), -1)

        y_offset = 25
        texts = [
            f" {hand_status}",
            f" {move_status}",
            f" {video_status}",
            f" {current_fps:.1f}"
        ]
        for i, text in enumerate(texts):
            cv2.putText(frame, text, (10, y_offset + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

    def run_webcam(self):
        """Loop utama webcam - proses deteksi dan update status."""
        print("[INFO] Thread webcam dimulai.")

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("[WARNING] Gagal membaca frame dari webcam.")
                break

            # Konversi BGR -> RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb_frame)

            # Kirim ke MediaPipe (async)
            self.landmarker.detect_async(mp_image, time.time_ns())
            self.result_event.clear()

            # Ambil hasil jika sudah ada (non-blocking)
            result = None
            if self.result_event.wait(timeout=0.05):
                result = self.latest_result

            # Proses hasil
            hand_count = 0
            hand_landmarks_list = []

            if result and result.hand_landmarks:
                hand_count = len(result.hand_landmarks)
                hand_landmarks_list = result.hand_landmarks
                frame = self.draw_hand_landmarks(frame, result)

            # Hitung pergerakan semua tangan
            movement_distance = self.detect_movement(hand_landmarks_list)

            # Reset prev_wrist jika jumlah tangan berubah
            if hand_count != self._last_hand_count:
                # prev_wrist fixed length 2; reset entries for hands no longer seen
                for i in range(hand_count, 2):
                    self.prev_wrist[i] = None
                self._last_hand_count = hand_count

            # Update status video
            self.update_video_state(movement_distance, hand_count)

            # Hitung FPS
            self.fps_counter += 1
            elapsed = time.time() - self.fps_time
            if elapsed >= 1.0:
                self.fps = self.fps_counter / elapsed
                self.fps_counter = 0
                self.fps_time = time.time()

            # Overlay dan tampilkan
            frame = self.draw_status_overlay(frame, hand_count)
            cv2.imshow("Webcam - Hand Gesture Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

        print("[INFO] Thread webcam berhenti.")

    def run_video(self):
        """Loop video popup - CV2 untuk video + VLC untuk audio."""
        print("[INFO] Thread video dimulai.")

        while self.running:
            should_show = False
            with self.lock:
                should_show = self.video_playing

            if should_show:
                ret, video_frame = self.video_cap.read()
                if not ret:
                    self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.vlc_player.stop()
                    self.vlc_player.play()
                else:
                    video_frame = cv2.resize(video_frame, (VIDEO_WIDTH, VIDEO_HEIGHT))
                    cv2.imshow("Video Popup", video_frame)
                    cv2.waitKey(1)

                # Sinkron audio dengan video loop
                audio_playing = self.vlc_player.get_state() == vlc.State.Playing
                audio_len = self.vlc_player.get_length()
                audio_time = self.vlc_player.get_time()
                if not audio_playing and audio_len > 0 and audio_time >= audio_len - 200:
                    self.vlc_player.stop()
                    self.vlc_player.play()
                elif not audio_playing:
                    self.vlc_player.play()
            else:
                try:
                    cv2.destroyWindow("Video Popup")
                except cv2.error:
                    pass
                if self.vlc_player.get_state() == vlc.State.Playing:
                    self.vlc_player.pause()

            time.sleep(self._frame_delay)

        try:
            cv2.destroyWindow("Video Popup")
        except cv2.error:
            pass
        self.vlc_player.stop()
        print("[INFO] Thread video berhenti.")

    def start(self):
        """Jalankan kedua loop dalam satu thread (event loop cv2)."""
        self.running = True
        self.thread_video = threading.Thread(target=self.run_video, daemon=True)
        self.thread_video.start()
        self.run_webcam()
        self.stop()

    def stop(self):
        """Bersihkan semua resource."""
        self.running = False

        if self.cap is not None:
            self.cap.release()
            print("[INFO] Webcam released.")

        if hasattr(self, 'video_cap') and self.video_cap is not None:
            self.video_cap.release()
            print("[INFO] Video capture released.")

        if self.vlc_player is not None:
            self.vlc_player.stop()
            self.vlc_player.release()
            print("[INFO] VLC player released.")

        if self.landmarker is not None:
            self.landmarker.close()
            print("[INFO] HandLandmarker closed.")

        cv2.destroyAllWindows()
        print("[INFO] Program selesai.")


# =============================================================================
# TITIK MASUK UTAMA
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  HAND GESTURE VIDEO CONTROLLER")
    print("  Tekan 'Q' di jendela webcam untuk keluar")
    print("=" * 60)
    print()

    try:
        controller = HandGestureVideoController()
        controller.start()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupt diterima.")
        if 'controller' in dir():
            controller.stop()
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)