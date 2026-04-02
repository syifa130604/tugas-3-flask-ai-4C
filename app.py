from flask import Flask, render_template, request
from model import prediksi
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    tv = None
    bulan = None
    tahun = None

    # Load data
    data = pd.read_csv("dataset.csv")
    data['Bulan'] = [i % 12 + 1 for i in range(len(data))]
    data['Tahun'] = [2020 + (i // 12) for i in range(len(data))]

    X = data[['TV', 'Bulan', 'Tahun']]
    y = data['Sales']

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    if request.method == "POST":
        tv = float(request.form["tv"])
        bulan = int(request.form["bulan"])
        tahun = int(request.form["tahun"])
        hasil = prediksi(tv, bulan, tahun)

    # Grafik
    plt.figure()
    plt.scatter(data['TV'], y, label="Data")
    plt.plot(data['TV'], y_pred, label="Regresi")

    if tv is not None and hasil is not None:
        plt.scatter(tv, hasil, color='red', label="Prediksi")

    plt.xlabel("TV")
    plt.ylabel("Sales")
    plt.title("Grafik Prediksi")
    plt.legend()

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.savefig("static/grafik.png")
    plt.close()

    return render_template("index.html", hasil=hasil)

if __name__ == "__main__":
    app.run(debug=True)