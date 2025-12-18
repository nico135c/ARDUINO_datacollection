import time
import signal
import sys
from core import StateMonitor, StockLevelMonitor


def main():
    print("[INFO] Starting monitors...")

    state_monitor = StateMonitor(
        port="/dev/ttyACM0"
    )

    stock_monitor = StockLevelMonitor(
        port="/dev/ttyACM1",
        bot_model_path="RandomForest_bottom.pkl",
        top_model_path="RandomForest_top.pkl",
    )

    state_monitor.start()
    stock_monitor.start()

    print("[INFO] Monitors running")

    def shutdown_handler(sig, frame):
        print("\n[INFO] Shutting down...")
        state_monitor.stop()
        stock_monitor.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
