import sys
import os
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

def test_mongo_connection():
    print("Testing MongoDB connection...")
    try:
        from pymongo import MongoClient
        if not MONGO_URI:
            print("MONGO_URI not found in environment.")
            return

        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        print("✅ Successfully connected to MongoDB!")
    except ImportError:
        print("❌ pymongo is not installed. Please install it using `pip install pymongo`")
    except Exception as e:
        print(f"❌ Failed to connect to MongoDB: {e}")

if __name__ == "__main__":
    test_mongo_connection()