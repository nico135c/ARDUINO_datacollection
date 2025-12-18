import time
import threading
import serial
import psycopg2
import joblib
import numpy as np


# =========================
# Arduino Serial Reader
# =========================
class ArduinoReader:
    def __init__(self, port, baud=115200, timeout=1):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.ser = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baud, timeout=self.timeout)
        time.sleep(2)

    def read_line(self):
        if self.ser and self.ser.in_waiting > 0:
            return self.ser.readline().decode("utf-8", errors="replace").strip()
        return None

    def close(self):
        if self.ser:
            self.ser.close()


# =========================
# Machine Learning Model
# =========================
class MLModel:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)

    def predict(self, features):
        features = np.array(features).reshape(1, -1)
        return self.model.predict(features)[0]


# =========================
# PostgreSQL Publisher
# =========================
class PostgresPublisher:
    def __init__(self, table):
        self.table = table
        self.credentials = self._read_credentials("db_credentials_local.txt")

        self.conn = self._connect()
        self.cur = self.conn.cursor()

        self._ensure_table()

    def _read_credentials(self, path):
        creds = {}
        with open(path, "r") as f:
            for line in f:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    creds[key] = value
        return creds

    def _connect(self):
        try:
            return psycopg2.connect(
                dbname=self.credentials["database"],
                user=self.credentials["user"],
                password=self.credentials.get("password"),
                host=self.credentials["host"],
                port=self.credentials.get("port", 5433)
            )
        except Exception:
            print("[AUTH] Password failed, trying peer authentication...")
            return psycopg2.connect(
                dbname=self.credentials["database"],
                user=self.credentials["user"],
                host=self.credentials["host"],
                port=self.credentials.get("port", 5433)
            )

    def _ensure_table(self):
        if self.table == "accelerometer_station_state":
            self.cur.execute("""
                CREATE TABLE IF NOT EXISTS accelerometer_station_state (
                    id SERIAL PRIMARY KEY,
                    station_name TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT NOW()
                );
            """)

        elif self.table == "stock_levels":
            self.cur.execute("""
                CREATE TABLE IF NOT EXISTS stock_levels (
                    id SERIAL PRIMARY KEY,
                    module TEXT NOT NULL,
                    stock_level INTEGER NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT NOW()
                );
            """)

        else:
            raise ValueError(f"Unknown table name: {self.table}")

        self.conn.commit()

    def insert(self, data: dict):
        print(f"[DB INSERT] table={self.table}, data={data}")

        columns = list(data.keys())
        values = list(data.values())

        query = f"""
            INSERT INTO {self.table} ({', '.join(columns)})
            VALUES ({', '.join(['%s'] * len(values))});
        """

        self.cur.execute(query, values)
        self.conn.commit()

    def close(self):
        self.cur.close()
        self.conn.close()


# =========================
# Station State Monitor
# =========================
class StateMonitor:
    def __init__(self, port):
        self.table = "accelerometer_station_state"
        self.arduino = ArduinoReader(port)
        self.arduino.connect()

        self.db = PostgresPublisher(self.table)

        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self.arduino.close()
        self.db.close()

    def _run(self):
        last_state = None
        while self._running:
            raw = self.arduino.read_line()
            if not raw:
                continue

            state = self.classify_state(raw)
            if state is None:
                continue

            if state != last_state:
                self.db.insert({
                    "station_name": "Drill Station Accelerometer Module",
                    "state": state
                })
                last_state = state

    def classify_state(self, raw):
        try:
            for part in raw.split():
                if part.startswith("state="):
                    return "true"
            return "false"
        except Exception:
            return None


# =========================
# Stock Level Monitor
# =========================
class StockLevelMonitor:
    def __init__(self, port, bot_model_path, top_model_path):
        self.table = "stock_levels"
        self.arduino = ArduinoReader(port)
        self.arduino.connect()

        self.bot_model = MLModel(bot_model_path)
        self.top_model = MLModel(top_model_path)

        self.db = PostgresPublisher(self.table)

        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self.arduino.close()
        self.db.close()

    def _run(self):
        last_bot = last_top = None

        while self._running:
            raw = self.arduino.read_line()
            if not raw:
                continue

            values = self.parse(raw)
            if values is None:
                continue

            bot_pred = int(self.bot_model.predict([values[0]]))
            top_pred = int(self.top_model.predict([values[1]]))

            if bot_pred != last_bot:
                self.db.insert({
                    "module": "Bottom Cover Stocklevel",
                    "stock_level": bot_pred
                })
                last_bot = bot_pred

            if top_pred != last_top:
                self.db.insert({
                    "module": "Top Cover Stocklevel",
                    "stock_level": top_pred
                })
                last_top = top_pred

    def parse(self, raw):
        try:
            parts = raw.split("|")
            bottom = int(parts[0].split(":")[1].strip())
            top = int(parts[1].split(":")[1].strip())
            return bottom, top
        except (IndexError, ValueError):
            return None