from pathlib import Path
from collections import Counter
import librosa


def get_audio_files(data_dir):
    file_paths = []
    labels = []

    for path in sorted(Path(data_dir).rglob("*.wav")):
        label = path.stem.lower()

        if label in ("a", "e", "i", "o", "u"):
            file_paths.append(str(path))
            labels.append(label)

    return file_paths, labels


def load_audio(file_path, sr=16000):
    y, sr = librosa.load(file_path, sr=sr)
    return y, sr


if __name__ == "__main__":
    folders = [
        "data/NguyenAmHuanLuyen-16k",
        "data/NguyenAmKiemThu-16k"
    ]

    for folder in folders:
        files, labels = get_audio_files(folder)

        print("\nDataset:", folder)
        print("So luong file:", len(files))
        print("Phan bo nhan:", dict(Counter(labels)))

        if files:
            y, sr = load_audio(files[0])
            print("Sample rate:", sr)
            print("So mau:", len(y))