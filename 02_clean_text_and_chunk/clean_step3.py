from pymongo import MongoClient
from bson import ObjectId

client = MongoClient("mongodb://localhost:27017/")
db = client["ai_tutor"]

src = db["clean_chunks_v3"]
dst = db["clean_chunks_v4"]

delete_ids = [
  ObjectId("692d517ccea6d5074d5c7b63"),
  ObjectId("692d517dcea6d5074d5c7b64"),
  ObjectId("692d5181cea6d5074d5c7b65"),
  ObjectId("692d5183cea6d5074d5c7b66"),
  ObjectId("692d5189cea6d5074d5c7b67"),
  ObjectId("692d518ecea6d5074d5c7b68"),
  ObjectId("692d5196cea6d5074d5c7b6a"),
  ObjectId("692d51a2cea6d5074d5c7b6e"),
  ObjectId("692d51a7cea6d5074d5c7b6f"),
  ObjectId("692d51aacea6d5074d5c7b70"),
  ObjectId("692d51accea6d5074d5c7b71"),
  ObjectId("692d51adcea6d5074d5c7b72"),
  ObjectId("692d51b1cea6d5074d5c7b73"),
  ObjectId("692d51b4cea6d5074d5c7b74"),
  ObjectId("692d51bdcea6d5074d5c7b76"),
  ObjectId("692d51c0cea6d5074d5c7b77"),
  ObjectId("692d51c5cea6d5074d5c7b78"),
  ObjectId("692d51d6cea6d5074d5c7b7a"),
  ObjectId("692d51dacea6d5074d5c7b7c"),
  ObjectId("692d51dccea6d5074d5c7b7d"),
  ObjectId("692d51e0cea6d5074d5c7b7e"),
  ObjectId("692d51eacea6d5074d5c7b7f"),
  ObjectId("692d51eecea6d5074d5c7b80"),
  ObjectId("692d51f0cea6d5074d5c7b81"),
  ObjectId("692d51f6cea6d5074d5c7b82"),
  ObjectId("692d51f8cea6d5074d5c7b83"),
  ObjectId("692d5202cea6d5074d5c7b84"),
  ObjectId("692d5206cea6d5074d5c7b85"),
  ObjectId("692d5212cea6d5074d5c7b86"),
  ObjectId("692d5217cea6d5074d5c7b87"),
  ObjectId("692d521ecea6d5074d5c7b89"),
  ObjectId("692d5222cea6d5074d5c7b8a"),
  ObjectId("692d5226cea6d5074d5c7b8b"),
  ObjectId("692d522dcea6d5074d5c7b8c"),
  ObjectId("692d5233cea6d5074d5c7b8d"),
  ObjectId("692d5236cea6d5074d5c7b8e"),
  ObjectId("692d523ecea6d5074d5c7b8f"),
  ObjectId("692d5249cea6d5074d5c7b92"),
  ObjectId("692d5251cea6d5074d5c7b93"),
  ObjectId("692d526acea6d5074d5c7b95"),
  ObjectId("692d5274cea6d5074d5c7b96"),
  ObjectId("692d5276cea6d5074d5c7b98"),
  ObjectId("692d5288cea6d5074d5c7b99"),
  ObjectId("692d5ae1cea6d5074d5c7d63"),
  ObjectId("692d5ae5cea6d5074d5c7d64"),
  ObjectId("692d5ae9cea6d5074d5c7d65"),
  ObjectId("692d52a4cea6d5074d5c7b9f"),
  ObjectId("692d52a6cea6d5074d5c7ba0"),
  ObjectId("692d52abcea6d5074d5c7ba1"),
  ObjectId("692d5e88cea6d5074d5c7e34"),
  ObjectId("692d5e89cea6d5074d5c7e35"),
  ObjectId("692d5e8ccea6d5074d5c7e36"),
  ObjectId("692d5e8ecea6d5074d5c7e37"),
  ObjectId("692d5e90cea6d5074d5c7e38")
]


cursor = src.find({"_id": {"$nin": delete_ids}})


docs_to_insert = [doc for doc in cursor]

if docs_to_insert:
    dst.insert_many(docs_to_insert)
    print(f"Inserted {len(docs_to_insert)} documents into clean_chunks_v4.")
else:
    print("No documents to insert.")
