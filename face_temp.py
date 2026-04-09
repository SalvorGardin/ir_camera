#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thermal Camera Viewer с детекцией лица для macOS
Камера: AFN_Cap video | Разрешение: 320x240
Функция: Измерение средней температуры лица (100 точек)
"""

import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


class ThermalCamera:
    """Класс для захвата и обработки данных с тепловой камеры"""

    DEVICE_NAME = "AFN_Cap video"
    WIDTH = 720
    HEIGHT = 480
    FPS = 30
    FLIP_HORIZONTAL = True
    FACE_POINTS_COUNT = 100

    def __init__(self, device_name: str = None):
        self.device_name = device_name or self.DEVICE_NAME
        self.device_index: Optional[int] = None
        self.width = self.WIDTH
        self.height = self.HEIGHT
        self.fps = self.FPS
        self.frame_size = self.width * self.height
        self.process: Optional[subprocess.Popen] = None
        self.flip_horizontal = self.FLIP_HORIZONTAL
        self.face_points_count = self.FACE_POINTS_COUNT

        # Загрузка каскада для детекции лиц
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.calibration = {
            "emissivity": 0.98,
            "temp_min": 35.0,
            "temp_max": 44.0,
            "temp_offset": -4.0,
        }

        self.frame_count = 0
        self.start_time = time.time()
        self.save_dir = Path("./thermal_data")
        self.save_dir.mkdir(exist_ok=True)
        self.all_temps: List[float] = []
        self.all_face_temps: List[float] = []
        self.session_start = datetime.now()

    @staticmethod
    def list_devices() -> List[Dict]:
        """Получает список видеоустройств macOS"""
        cmd = ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
        devices = []

        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
            )

            in_video_section = False
            for line in result.stdout.split("\n"):
                if "AVFoundation video devices" in line:
                    in_video_section = True
                    continue
                elif "AVFoundation audio devices" in line:
                    in_video_section = False
                    continue

                if in_video_section:
                    match = re.search(r"\[(\d+)\]\s+(.+)$", line)
                    if match:
                        devices.append(
                            {
                                "index": int(match.group(1)),
                                "name": match.group(2).strip(),
                            }
                        )
        except Exception:
            pass

        return devices

    @classmethod
    def find_device_by_name(cls, name: str) -> Optional[int]:
        """Ищет индекс устройства по имени"""
        devices = cls.list_devices()

        for dev in devices:
            if name.lower() in dev["name"].lower():
                return dev["index"]

        return None

    def _build_ffmpeg_command(self) -> List[str]:
        """Собирает команду FFmpeg"""
        return [
            "ffmpeg",
            "-f",
            "avfoundation",
            "-video_size",
            f"{self.width}x{self.height}",
            "-framerate",
            str(self.fps),
            "-i",
            self.device_name,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-preset",
            "ultrafast",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "pipe:1",
        ]

    def start(self) -> bool:
        """Запускает захват"""
        self.device_index = self.find_device_by_name(self.device_name)

        if self.device_index is None:
            print(f"❌ Камера '{self.device_name}' не найдена")
            return False

        self.command = self._build_ffmpeg_command()

        try:
            self.process = subprocess.Popen(
                self.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self.frame_size,
            )

            time.sleep(1)

            if self.process.poll() is not None:
                self.stop()
                return False

            if self.read_frame() is None:
                self.stop()
                return False

            return True

        except Exception:
            self.stop()
            return False

    def read_frame(self) -> Optional[np.ndarray]:
        """Читает кадр"""
        if self.process is None or self.process.poll() is not None:
            return None

        try:
            raw_frame = self.process.stdout.read(self.frame_size)
            if len(raw_frame) != self.frame_size:
                return None

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                (self.height, self.width)
            )
            self.frame_count += 1
            return frame
        except Exception:
            return None

    def flip_frame(self, frame: np.ndarray) -> np.ndarray:
        """Отражает кадр по горизонтали"""
        if self.flip_horizontal:
            return cv2.flip(frame, 1)
        return frame

    def normalize_to_uint8(self, frame: np.ndarray) -> np.ndarray:
        """
        Конвертирует float-кадр в uint8 для детекции OpenCV.
        ⚠️ Используется ТОЛЬКО для детекции лиц, не для измерений!
        """
        if frame.dtype == np.uint8:
            return frame

        min_val = np.min(frame)
        max_val = np.max(frame)

        if max_val > min_val:
            normalized = ((frame - min_val) / (max_val - min_val) * 255).astype(
                np.uint8
            )
        else:
            normalized = np.zeros_like(frame, dtype=np.uint8)

        return normalized

    def detect_face(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Обнаруживает лицо на кадре.
        ⚠️ Требует uint8 изображение (0-255)!
        """
        # Конвертируем в uint8 если нужно
        if frame.dtype != np.uint8:
            frame = self.normalize_to_uint8(frame)

        # Детекция лиц
        faces = self.face_cascade.detectMultiScale(
            frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30), maxSize=(200, 200)
        )

        if len(faces) > 0:
            return tuple(faces[0])
        return None

    def sample_face_points(
        self,
        temp_frame: np.ndarray,
        face_rect: Tuple[int, int, int, int],
        n_points: int = None,
    ) -> np.ndarray:
        """
        Выбирает N случайных точек из области лица для анализа температуры.
        ⚠️ temp_frame должен быть в °C (float)!
        """
        if n_points is None:
            n_points = self.face_points_count

        x, y, w, h = face_rect

        x = max(0, x)
        y = max(0, y)
        w = min(w, self.width - x)
        h = min(h, self.height - y)

        if w <= 0 or h <= 0:
            return np.array([])

        face_region = temp_frame[y : y + h, x : x + w]

        if face_region.size >= n_points:
            indices = np.random.choice(face_region.size, size=n_points, replace=True)
            temperatures = face_region.flatten()[indices]
        else:
            temperatures = face_region.flatten()

        return temperatures

    def get_face_temperature(
        self, raw_frame: np.ndarray, temp_frame: np.ndarray
    ) -> Optional[Dict]:
        """
        Вычисляет среднюю температуру лица.

        :param raw_frame: RAW кадр (uint8) для детекции лица
        :param temp_frame: Кадр с температурами (float, °C) для измерений
        :return: Словарь со статистикой или None если лицо не найдено
        """
        # Детекция лица на RAW кадре (uint8)
        face_rect = self.detect_face(raw_frame)

        if face_rect is None:
            return None

        # Сэмплирование точек из температурного кадра
        face_points = self.sample_face_points(temp_frame, face_rect)

        if len(face_points) == 0:
            return None

        return {
            "found": True,
            "avg": float(np.mean(face_points)),
            "min": float(np.min(face_points)),
            "max": float(np.max(face_points)),
            "std": float(np.std(face_points)),
            "points_count": len(face_points),
            "face_rect": face_rect,
        }

    def raw_to_temperature(self, raw_value: np.ndarray) -> np.ndarray:
        """Конвертирует RAW в температуру (°C)"""
        temp = (raw_value.astype(float) / 255.0) * (
            self.calibration["temp_max"] - self.calibration["temp_min"]
        ) + self.calibration["temp_min"]
        temp += self.calibration["temp_offset"]
        temp = temp / self.calibration["emissivity"]
        return temp

    def get_temperature_stats(self, temp_frame: np.ndarray) -> Dict:
        """Получает общую статистику температуры кадра"""
        h, w = temp_frame.shape
        center_region = temp_frame[h // 2 - 15 : h // 2 + 15, w // 2 - 15 : w // 2 + 15]
        return {
            "min": float(np.min(temp_frame)),
            "max": float(np.max(temp_frame)),
            "avg": float(np.mean(temp_frame)),
            "center": float(np.mean(center_region)),
        }

    def apply_colormap(self, frame: np.ndarray) -> np.ndarray:
        """Применяет тепловую палитру"""
        min_val = np.percentile(frame, 2)
        max_val = np.percentile(frame, 98)
        if max_val > min_val:
            norm = np.clip(
                ((frame - min_val) / (max_val - min_val) * 255), 0, 255
            ).astype(np.uint8)
        else:
            norm = frame
        return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    def save_raw_frame(self, frame: np.ndarray, frame_id: int) -> str:
        """Сохраняет RAW кадр"""
        filename = self.save_dir / f"raw_{frame_id:06d}.npy"
        np.save(filename, frame)
        return str(filename)

    def save_temperature_frame(self, temp_frame: np.ndarray, frame_id: int) -> str:
        """Сохраняет температуры"""
        filename = self.save_dir / f"temp_{frame_id:06d}.npy"
        np.save(filename, temp_frame)
        return str(filename)

    def export_to_csv(self, temp_frame: np.ndarray, frame_id: int) -> str:
        """Экспорт в CSV"""
        filename = self.save_dir / f"temp_{frame_id:06d}.csv"
        np.savetxt(filename, temp_frame, delimiter=",", fmt="%.2f")
        return str(filename)

    def save_session_metadata(self, stats: Dict, face_stats: Optional[Dict]) -> str:
        """Сохраняет метаданные сессии"""
        metadata = {
            "session_start": self.session_start.isoformat(),
            "session_end": datetime.now().isoformat(),
            "camera": {
                "device_name": self.device_name,
                "device_index": self.device_index,
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "flip_horizontal": self.flip_horizontal,
                "face_points_count": self.face_points_count,
            },
            "calibration": self.calibration,
            "total_frames": self.frame_count,
            "final_stats": stats,
            "final_face_stats": face_stats,
        }
        filename = self.save_dir / "session_metadata.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        return str(filename)

    def stop(self):
        """Останавливает захват"""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None


class ThermalViewer:
    """Класс для отображения и управления"""

    def __init__(self, camera: ThermalCamera):
        self.camera = camera
        self.save_raw = False
        self.save_temp = False
        self.face_detection_enabled = True
        self.face_temp_history: List[float] = []

    def draw_ui(
        self, frame: np.ndarray, stats: Dict, face_stats: Optional[Dict], frame_id: int
    ) -> np.ndarray:
        """Рисует интерфейс с температурой лица"""
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        y = 28
        if face_stats is not None:
            face_temp = face_stats["avg"]
            cv2.putText(
                frame,
                f"FACE TEMP: {face_temp:.1f}°C",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Points: {face_stats['points_count']}",
                (280, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

            x, y_face, fw, fh = face_stats["face_rect"]
            cv2.rectangle(frame, (x, y_face), (x + fw, y_face + fh), (0, 255, 0), 2)
        else:
            cv2.putText(
                frame,
                "FACE: NOT DETECTED",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        y = 60
        cv2.putText(
            frame,
            f"Min: {stats['min']:.1f}°C",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"Max: {stats['max']:.1f}°C",
            (150, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
        )
        cv2.putText(
            frame,
            f"Avg: {stats['avg']:.1f}°C",
            (290, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            1,
        )

        y = 85
        if face_stats is not None:
            cv2.putText(
                frame,
                f"Face Min: {face_stats['min']:.1f}°C",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1,
            )
            cv2.putText(
                frame,
                f"Face Max: {face_stats['max']:.1f}°C",
                (150, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1,
            )
            cv2.putText(
                frame,
                f"Std: {face_stats['std']:.2f}",
                (290, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1,
            )

        cx, cy = w // 2, h // 2
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
        cv2.rectangle(frame, (cx - 20, cy - 20), (cx + 20, cy + 20), (255, 255, 255), 1)

        if self.save_raw or self.save_temp:
            cv2.putText(
                frame,
                "● REC",
                (w - 80, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        elapsed = time.time() - self.camera.start_time
        fps = self.camera.frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (w - 80, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

        status = "ON" if self.face_detection_enabled else "OFF"
        color = (0, 255, 0) if self.face_detection_enabled else (0, 0, 255)
        cv2.putText(
            frame,
            f"Face: {status}",
            (w - 100, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

        return frame

    def run(self):
        """Основной цикл"""
        cv2.namedWindow("Thermal View - Face Temperature", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Thermal View - Face Temperature", 800, 600)

        frame_id = 0

        print("📹 Захват идёт... Управление:")
        print("   [Q] Выход  |  [S] Скриншот  |  [R] RAW  |  [T] TEMP")
        print("   [C] CSV  |  [M] Metadata  |  [+/-] Калибровка | [F] Флип")
        print("   [D] Вкл/Выкл детекцию лица\n")

        try:
            while True:
                frame_raw = self.camera.read_frame()
                if frame_raw is None:
                    time.sleep(0.05)
                    continue

                # Конвертация в температуру
                temp_frame = self.camera.raw_to_temperature(frame_raw)
                stats = self.camera.get_temperature_stats(temp_frame)
                self.camera.all_temps.append(stats["center"])

                # Детекция и анализ лица
                face_stats = None
                if self.face_detection_enabled:
                    # ✅ ИСПРАВЛЕНО: передаём RAW (uint8) для детекции, temp (float) для измерений
                    frame_raw_flipped = self.camera.flip_frame(frame_raw.copy())
                    temp_frame_flipped = self.camera.flip_frame(temp_frame.copy())
                    face_stats = self.camera.get_face_temperature(
                        frame_raw_flipped, temp_frame_flipped
                    )

                    if face_stats is not None:
                        self.camera.all_face_temps.append(face_stats["avg"])
                        self.face_temp_history.append(face_stats["avg"])
                        if len(self.face_temp_history) > 100:
                            self.face_temp_history.pop(0)

                # Визуализация
                frame_color = self.camera.apply_colormap(frame_raw)
                frame_display = self.camera.flip_frame(frame_color)
                frame_display = self.draw_ui(frame_display, stats, face_stats, frame_id)

                if self.save_raw:
                    self.camera.save_raw_frame(frame_raw, frame_id)
                if self.save_temp:
                    self.camera.save_temperature_frame(temp_frame, frame_id)

                cv2.imshow("Thermal View - Face Temperature", frame_display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    fn = self.camera.save_dir / f"shot_{frame_id:06d}.png"
                    cv2.imwrite(str(fn), frame_display)
                elif key == ord("r"):
                    self.save_raw = not self.save_raw
                elif key == ord("t"):
                    self.save_temp = not self.save_temp
                elif key == ord("c"):
                    self.camera.export_to_csv(temp_frame, frame_id)
                elif key == ord("m"):
                    self.camera.save_session_metadata(stats, face_stats)
                elif key == ord("+") or key == ord("="):
                    self.camera.calibration["temp_max"] += 5
                elif key == ord("-"):
                    self.camera.calibration["temp_max"] = max(
                        10, self.camera.calibration["temp_max"] - 5
                    )
                elif key == ord("f"):
                    self.camera.flip_horizontal = not self.camera.flip_horizontal
                elif key == ord("d"):
                    self.face_detection_enabled = not self.face_detection_enabled

                frame_id += 1

        finally:
            final_stats = {
                "min": min(self.camera.all_temps) if self.camera.all_temps else 0,
                "max": max(self.camera.all_temps) if self.camera.all_temps else 0,
                "avg": sum(self.camera.all_temps) / len(self.camera.all_temps)
                if self.camera.all_temps
                else 0,
            }

            final_face_stats = None
            if self.camera.all_face_temps:
                final_face_stats = {
                    "min": min(self.camera.all_face_temps),
                    "max": max(self.camera.all_face_temps),
                    "avg": sum(self.camera.all_face_temps)
                    / len(self.camera.all_face_temps),
                    "measurements": len(self.camera.all_face_temps),
                }

            self.camera.save_session_metadata(final_stats, final_face_stats)
            self.camera.stop()
            cv2.destroyAllWindows()

            print("\n" + "=" * 60)
            print("📊 ИТОГОВАЯ СТАТИСТИКА СЕССИИ")
            print("=" * 60)
            if final_face_stats:
                print(f"🌡️ Температура лица:")
                print(f"   Средняя: {final_face_stats['avg']:.1f}°C")
                print(f"   Мин: {final_face_stats['min']:.1f}°C")
                print(f"   Макс: {final_face_stats['max']:.1f}°C")
                print(f"   Измерений: {final_face_stats['measurements']}")
            else:
                print("⚠️ Температура лица не измерялась")
            print("=" * 60)
            print(f"💾 Данные сохранены в: {self.camera.save_dir.absolute()}")


def main():
    """Точка входа"""
    print("=" * 70)
    print("🌡️  Thermal Camera Viewer с детекцией лица")
    print("📷 Камера: AFN_Cap video | 100 точек анализа")
    print("=" * 70)

    if platform.system() != "Darwin":
        print("⚠️ Скрипт оптимизирован для macOS")

    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ FFmpeg не найден. Установите: brew install ffmpeg")
        sys.exit(1)

    cam = ThermalCamera(device_name="AFN_Cap video")

    if not cam.start():
        print("❌ Не удалось запустить камеру")
        sys.exit(1)

    viewer = ThermalViewer(cam)
    viewer.run()


if __name__ == "__main__":
    main()
