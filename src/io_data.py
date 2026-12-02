import os
import librosa

def get_audio_files(data_dir):
    """ฟังก์ชันสำหรับดึงรายชื่อไฟล์ .wav ทั้งหมดในโฟลเดอร์"""
    file_paths = []
    labels = []
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.join(root, file)
                file_paths.append(file_path)
                
                # สมมติว่าชื่อไฟล์มีรูปแบบเช่น "01_a.wav", "02_e.wav" หรือมีสระ a,e,i,o,u อยู่ในชื่อ
                # คุณอาจจะต้องปรับแก้ตรงนี้ให้ตรงกับชื่อไฟล์จริงที่อาจารย์ให้มา
                if 'a' in file.lower(): labels.append('a')
                elif 'e' in file.lower(): labels.append('e')
                elif 'i' in file.lower(): labels.append('i')
                elif 'o' in file.lower(): labels.append('o')
                elif 'u' in file.lower(): labels.append('u')
                
    return file_paths, labels

def load_audio(file_path, sr=16000):
    """ฟังก์ชันอ่านไฟล์เสียง คืนค่ากลับมาเป็นอาร์เรย์สัญญาณ (y) และ sample rate (sr)"""
    y, sr = librosa.load(file_path, sr=sr)
    return y, sr


# เพิ่มส่วนนี้ลงไปที่ล่างสุดของไฟล์ io_data.py
if __name__ == "__main__":
    files, labels = get_audio_files('data/NguyenAmKiemThu-16k')
    print("so luong file:", len(files))
    print("vi du Label:", labels[:5])