import numpy as np
import random
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder



# 1. GENERATE DATA 


def generate_data(n=1000):
    X, y = [], []

    for _ in range(n):
        stress = random.randint(0, 2)
        anxiety = random.randint(0, 2)
        mood = random.randint(0, 2)
        sleep = random.randint(0, 2)
        burnout = random.randint(0, 1)

        fitur = [stress, anxiety, mood, sleep, burnout]

        if burnout == 1 and stress == 2:
            label = "Burnout"
        elif stress == 0 and anxiety == 0 and mood == 0:
            label = "Normal"
        elif stress == 1:
            label = "Stress Ringan"
        elif stress == 2:
            label = "Stress Berat"
        elif anxiety == 1:
            label = "Cemas Ringan"
        elif anxiety == 2:
            label = "Cemas Berat"
        elif mood == 2:
            label = "Depresi Ringan"
        else:
            label = "Depresi Berat"

        X.append(fitur)
        y.append(label)

    return np.array(X), np.array(y)



# 2. DATASET


X, y = generate_data(1000)

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)



# 3. MODEL NAIVE BAYES


model = GaussianNB()
model.fit(X_train, y_train)



# 4. EVALUASI


y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)



# 5. CONFUSION MATRIX


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.title(f"Confusion Matrix Naive Bayes\nAkurasi: {acc*100:.2f}%")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.show()



# 6. SCATTER PLOT AKTUAL vs PREDIKSI


idx = np.arange(len(y_test))
jitter = 0.15

y_test_jitter = y_test + np.random.uniform(-jitter, jitter, size=len(y_test))
y_pred_jitter = y_pred + np.random.uniform(-jitter, jitter, size=len(y_pred))

plt.figure(figsize=(12, 7))

# DATA AKTUAL (BIRU)
plt.scatter(
    idx,
    y_test_jitter,
    alpha=0.6,
    s=35,
    label="Data Aktual"
)

# DATA PREDIKSI (OREN)
plt.scatter(
    idx,
    y_pred_jitter,
    alpha=0.6,
    s=35,
    label="Data Prediksi"
)

plt.yticks(range(len(le.classes_)), le.classes_)
plt.xlabel("Index Data Uji")
plt.ylabel("Label Kelas")
plt.title("Scatter Plot Data Aktual vs Prediksi (Naive Bayes)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()



# 7. GUI TKINTER


class App:
    def __init__(self, root):
        root.title("Prediksi Kondisi Psikologis (Naive Bayes)")
        root.geometry("450x400")

        ttk.Label(
            root,
            text="Prediksi Kondisi Psikologis",
            font=("Arial", 16, "bold")
        ).pack(pady=10)

        self.inputs = {}

        self.create_dropdown("Stress", ["Rendah", "Sedang", "Tinggi"])
        self.create_dropdown("Anxiety", ["Rendah", "Sedang", "Tinggi"])
        self.create_dropdown("Mood", ["Baik", "Sedang", "Buruk"])
        self.create_dropdown("Sleep", ["Cukup", "Kurang", "Sangat Kurang"])
        self.create_dropdown("Burnout", ["Tidak", "Ya"])

        ttk.Button(root, text="PREDIKSI", command=self.predict).pack(pady=20)

        self.result = ttk.Label(root, text="Hasil: -",
                                font=("Arial", 14, "bold"))
        self.result.pack(pady=10)

    def create_dropdown(self, label, values):
        frame = ttk.Frame(root)
        frame.pack(pady=5)

        ttk.Label(frame, text=label, width=15).pack(side="left")
        cb = ttk.Combobox(frame, values=values, state="readonly", width=20)
        cb.current(0)
        cb.pack(side="left")

        self.inputs[label] = cb

    def predict(self):
        map3 = {
            "Rendah": 0, "Sedang": 1, "Tinggi": 2,
            "Baik": 0, "Buruk": 2,
            "Cukup": 0, "Kurang": 1, "Sangat Kurang": 2
        }
        map2 = {"Tidak": 0, "Ya": 1}

        data = [
            map3[self.inputs["Stress"].get()],
            map3[self.inputs["Anxiety"].get()],
            map3[self.inputs["Mood"].get()],
            map3[self.inputs["Sleep"].get()],
            map2[self.inputs["Burnout"].get()]
        ]

        pred = model.predict([data])
        label = le.inverse_transform(pred)[0]

        self.result.config(text=f"Hasil: {label}")
        messagebox.showinfo("Hasil Prediksi", f"Kondisi Psikologis:\n\n{label}")



 # 8. RUN GUI


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
