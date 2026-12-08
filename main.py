
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():

    print("\n" + "=" * 50)
    print("          IMDb NLP APPLICATION")
    print("=" * 50)

    print("\n1. Sentiment Analysis")
    print("2. Exit")

    while True:

        choice = input("\nEnter your choice (1-2): ").strip()

        if choice == "1":

            sentiment_path = os.path.join(
                BASE_DIR,
                "sentiment.py"
            )

            subprocess.run(
                [sys.executable, sentiment_path],
                cwd=BASE_DIR
            )

        elif choice == "2":

            print("\nApplication closed.")
            break

        else:

            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
