#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thermal Camera Viewer для macOS
Камера: AFN_Cap video | Разрешение: 720x480
"""

import subprocess
import numpy as np
import cv2
import sys
import platform
import time
import json
import re
from datetime import datetime
from typing import Optional, Dict, List
from pathlib import Path


class ThermalCamera:
    """Класс для захвата и обработки данных с тепловой камеры"""

    DEVICE_NAME = "AFN_Cap video"
    WIDTH = 800
    HEIGHT = 600
    FPS = 30
    FLIP_HORIZONTAL = True  # ← Флип кадра по горизонтали

    def __init__(self, device_name: str = None):
        self.device_name = device_name or self.DEVICE_NAME
        self.device_index: Optional[int] = None
        self.width = self.WIDTH
        self.height = self.HEIGHT
        self.fps = self.FPS
        self.frame_size = self.width * self.height
        self.process: Optional[subprocess.Popen] = None
        self.flip_horizontal = self.FLIP_HORIZONTAL

        self.calibration = {
            'emissivity': 0.97,
            'temp_min': 35.0,
            'temp_max': 42.0,
            'temp_offset': -4.0
        }

        self.frame_count = 0
        self.start_time = time.time()
        self.save_dir = Path("./thermal_data")
        self.save_dir.mkdir(exist_ok=True)
        self.all_temps: List[float] = []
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
                encoding='utf-8',
                errors='replace'
            )

            in_video_section = False
            for line in result.stdout.split('\n'):
                if 'AVFoundation video devices' in line:
                    in_video_section = True
                    continue
                elif 'AVFoundation audio devices' in line:
                    in_video_section = False
                    continue

                if in_video_section:
                    match = re.search(r'\[(\d+)\]\s+(.+)$', line)
                    if match:
                        devices.append({
                            'index': int(match.group(1)),
                            'name': match.group(2).strip()
                        })
        except Exception:
            pass

        return devices

    @classmethod
    def find_device_by_name(cls, name: str) -> Optional[int]:
        """Ищет индекс устройства по имени"""
        devices = cls.list_devices()

        for dev in devices:
            if name.lower() in dev['name'].lower():
                return dev['index']

        return None

    def _build_ffmpeg_command(self) -> List[str]:
        """Собирает команду FFmpeg"""
        return [
            "ffmpeg",
            "-f", "avfoundation",
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(self.fps),
            "-i", self.device_name,
            "-f", "rawvideo",
            "-pix_fmt", "gray",
            "-preset", "ultrafast",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "pipe:1"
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
                bufsize=self.frame_size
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

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width))
            self.frame_count += 1
            return frame
        except Exception:
            return None

    def flip_frame(self, frame: np.ndarray) -> np.ndarray:
        """Отражает кадр по горизонтали если включено"""
        if self.flip_horizontal:
            return cv2.flip(frame, 1)  # 1 = горизонтальный флип
        return frame

    def raw_to_temperature(self, raw_value: np.ndarray) -> np.ndarray:
        """Конвертирует RAW в температуру (°C)"""
        temp = (raw_value.astype(float) / 255.0) * (
                self.calibration['temp_max'] - self.calibration['temp_min']
        ) + self.calibration['temp_min']
        temp += self.calibration['temp_offset']
        temp = temp / self.calibration['emissivity']
        return temp

    def get_temperature_stats(self, temp_frame: np.ndarray) -> Dict:
        """Получает статистику температуры"""
        h, w = temp_frame.shape
        center_region = temp_frame[h // 2 - 15:h // 2 + 15, w // 2 - 15:w // 2 + 15]
        return {
            'min': float(np.min(temp_frame)),
            'max': float(np.max(temp_frame)),
            'avg': float(np.mean(temp_frame)),
            'center': float(np.mean(center_region))
        }

    def apply_colormap(self, frame: np.ndarray) -> np.ndarray:
        """Применяет тепловую палитру"""
        min_val = np.percentile(frame, 2)
        max_val = np.percentile(frame, 98)
        if max_val > min_val:
            norm = np.clip(((frame - min_val) / (max_val - min_val) * 255), 0, 255).astype(np.uint8)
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
        np.savetxt(filename, temp_frame, delimiter=',', fmt='%.2f')
        return str(filename)

    def save_session_metadata(self, stats: Dict) -> str:
        """Сохраняет метаданные сессии"""
        metadata = {
            'session_start': self.session_start.isoformat(),
            'session_end': datetime.now().isoformat(),
            'camera': {
                'device_name': self.device_name,
                'device_index': self.device_index,
                'width': self.width,
                'height': self.height,
                'fps': self.fps,
                'flip_horizontal': self.flip_horizontal
            },
            'calibration': self.calibration,
            'total_frames': self.frame_count,
            'final_stats': stats
        }
        filename = self.save_dir / "session_metadata.json"
        with open(filename, 'w', encoding='utf-8') as f:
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

    def draw_ui(self, frame: np.ndarray, stats: Dict, frame_id: int) -> np.ndarray:
        """Рисует интерфейс"""
        h, w = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        y = 25
        cv2.putText(frame, f"Min: {stats['min']:.1f}°C", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(frame, f"Max: {stats['max']:.1f}°C", (150, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.putText(frame, f"Avg: {stats['avg']:.1f}°C", (290, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.putText(frame, f"Center: {stats['center']:.1f}°C", (10, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cx, cy = w // 2, h // 2
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
        cv2.rectangle(frame, (cx - 20, cy - 20), (cx + 20, cy + 20), (255, 255, 255), 1)

        if self.save_raw or self.save_temp:
            cv2.putText(frame, "● REC", (w - 80, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        elapsed = time.time() - self.camera.start_time
        fps = self.camera.frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 80, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return frame

    def run(self):
        """Основной цикл"""
        cv2.namedWindow("Thermal View", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Thermal View", 800, 600)

        frame_id = 0

        try:
            while True:
                frame_raw = self.camera.read_frame()
                if frame_raw is None:
                    time.sleep(0.05)
                    continue

                temp_frame = self.camera.raw_to_temperature(frame_raw)
                stats = self.camera.get_temperature_stats(temp_frame)
                self.camera.all_temps.append(stats['center'])

                frame_color = self.camera.apply_colormap(frame_raw)

                # ← Флип кадра перед отображением
                frame_display = self.camera.flip_frame(frame_color)
                frame_display = self.draw_ui(frame_display, stats, frame_id)

                if self.save_raw:
                    # Сохраняем оригинальный (не flipped) кадр
                    self.camera.save_raw_frame(frame_raw, frame_id)
                if self.save_temp:
                    self.camera.save_temperature_frame(temp_frame, frame_id)

                cv2.imshow("Thermal View", frame_display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    fn = self.camera.save_dir / f"shot_{frame_id:06d}.png"
                    cv2.imwrite(str(fn), frame_display)
                elif key == ord('r'):
                    self.save_raw = not self.save_raw
                elif key == ord('t'):
                    self.save_temp = not self.save_temp
                elif key == ord('c'):
                    self.camera.export_to_csv(temp_frame, frame_id)
                elif key == ord('m'):
                    self.camera.save_session_metadata(stats)
                elif key == ord('+') or key == ord('='):
                    self.camera.calibration['temp_max'] += 5
                elif key == ord('-'):
                    self.camera.calibration['temp_max'] = max(10, self.camera.calibration['temp_max'] - 5)
                elif key == ord('f'):
                    # Toggle флип на лету
                    self.camera.flip_horizontal = not self.camera.flip_horizontal
                    print(f"🔄 Flip: {'ON' if self.camera.flip_horizontal else 'OFF'}")

                frame_id += 1

        finally:
            if self.camera.all_temps:
                final_stats = {
                    'min': min(self.camera.all_temps),
                    'max': max(self.camera.all_temps),
                    'avg': sum(self.camera.all_temps) / len(self.camera.all_temps)
                }
                self.camera.save_session_metadata(final_stats)
            self.camera.stop()
            cv2.destroyAllWindows()


def main():
    """Точка входа"""
    if platform.system() != "Darwin":
        print("⚠️ Скрипт оптимизирован для macOS")

    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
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