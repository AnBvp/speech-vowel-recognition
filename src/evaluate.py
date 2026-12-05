import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def danh_gia_mo_hinh(y_true, y_pred, title="Confusion Matrix"):
    """Hàm tính độ chính xác và vẽ ma trận nhầm lẫn"""
    acc = accuracy_score(y_true, y_pred)
    print(f"Độ chính xác tổng hợp: {acc * 100:.2f}%")
    
    # Vẽ Confusion Matrix
    labels = ['a', 'e', 'i', 'o', 'u']
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel('Nhãn dự đoán (Predicted)')
    plt.ylabel('Nhãn thực tế (True)')
    plt.show()
    
    return acc, cm

def tinh_khoang_cach_euclidean(vector_test, vector_dai_dien):
    """Tính khoảng cách Euclidean giữa 2 vector"""
    return np.linalg.norm(vector_test - vector_dai_dien)