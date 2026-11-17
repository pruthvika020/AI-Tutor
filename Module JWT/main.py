from datetime import datetime, timedelta
from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from passlib.context import CryptContext
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import jwt
import os

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM")
MONGO_URI = os.getenv("MONGO_URI")

app = FastAPI()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
client = AsyncIOMotorClient(MONGO_URI)
user_collection = client.mydb.users

class User(BaseModel):
    username: str
    password: str   

def create_access_token(data: dict):
    return jwt.encode({**data, "exp": datetime.utcnow()+timedelta(minutes=30)}, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Header(...)):
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])["username"]
    except Exception:
        raise HTTPException(status_code=401, detail={"message":"Invalid token"})
    
@app.post("/signup")
async def signup(user: User):
    if await user_collection.find_one({"username": user.username}):

        raise HTTPException(status_code=400, detail={"message":"Username already exists"})
    await user_collection.insert_one({"username": user.username, "password": pwd_context.hash(user.password)})
    return JSONResponse(content={"message":"User created successfully"}, status_code=201)

@app.post("/signin")
async def signin(user: User):
    db_user = await user_collection.find_one({"username": user.username})
    if not db_user or not pwd_context.verify(user.password, db_user["password"]):
        raise HTTPException(status_code=401, detail={"message":"Invalid username or password"})
    token = create_access_token({"username": user.username})
    return JSONResponse(content={"access_token": token}, status_code=200)

@app.get("/protected")
async def protected_route(username: str = Depends(get_current_user)):
    return JSONResponse(content={"message": f"Hello, {username}. You have access to this protected route."}, status_code=200)