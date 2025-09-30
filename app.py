import os
import numpy as np
import librosa
import io
from flask import Flask, request, jsonify
from pydub import AudioSegment

app = Flask(__name__)

# Thư mục chứa các mẫu A-Z (đặt ngay cạnh app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
alphabet_folder = os.path.join(BASE_DIR, "alphabet")

# Đọc tất cả file .wav trong thư mục alphabet
alphabet_files = {
    f[0].upper(): os.path.join(alphabet_folder, f)
    for f in os.listdir(alphabet_folder) if f.endswith(".wav")
}


def get_mfcc(segment_or_path):
    """Trích xuất đặc trưng MFCC từ audio"""
    if isinstance(segment_or_path, AudioSegment):
        # xuất sang bytes thay vì file
        buffer = io.BytesIO()
        segment_or_path.export(buffer, format="wav")
        buffer.seek(0)
        y, sr = librosa.load(buffer, sr=16000)
    else:
        y, sr = librosa.load(segment_or_path, sr=16000)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc, axis=1)


# Tính MFCC cho từng chữ cái A-Z trước
alphabet_mfcc = {letter: get_mfcc(path) for letter, path in alphabet_files.items()}


@app.route("/recognize", methods=["POST"])
def recognize():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    # Đọc file mp3 trực tiếp từ RAM
    sound = AudioSegment.from_file(file.stream, format="mp3")
    sound = sound.set_channels(1).set_frame_rate(16000)

    # Chia thành 5 đoạn (5 ký tự)
    num_letters = 5
    chunk_length_ms = len(sound) // num_letters
    chunks = [sound[i * chunk_length_ms:(i + 1) * chunk_length_ms] for i in range(num_letters)]

    # Nhận diện từng đoạn
    result = []
    for chunk in chunks:
        chunk_mfcc = get_mfcc(chunk)
        best_match, best_score = None, -1
        for letter, mfcc in alphabet_mfcc.items():
            score = np.dot(chunk_mfcc, mfcc) / (np.linalg.norm(chunk_mfcc) * np.linalg.norm(mfcc))
            if score > best_score:
                best_score, best_match = score, letter
        result.append(best_match)

    return jsonify({
        "letters": result,
        "string": "".join(result)
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
