import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("dataset.csv")

# Tambahkan kolom bulan & tahun manual
data['Bulan'] = [i % 12 + 1 for i in range(len(data))]
data['Tahun'] = [2020 + (i // 12) for i in range(len(data))]

X = data[['TV', 'Bulan', 'Tahun']]
y = data['Sales']

model = LinearRegression()
model.fit(X, y)

def prediksi(tv, bulan, tahun):
    hasil = model.predict([[tv, bulan, tahun]])
    return round(hasil[0], 2)