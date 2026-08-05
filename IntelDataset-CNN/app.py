## --- IMPORTS --- ## 
import torch

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from io import BytesIO

## CUSTOM FILES IMPORT
from model import CNN
from transforms import eval_transform

##🛑🛑🛑 LIFE SPAN MANAGMENT 🛑🛑🛑
## This function call ensures the model loaded **ONCE** on startup
## avoiding loading model with each request
## which will make milliseconds to seconds delay for each request

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ml_models = {}

@asynccontextmanager
async def lifespan(app:FastAPI):
    #loading model from file : 
    cp = torch.load(
        "model.pt",
        map_location=DEVICE,
        weights_only=True
    )

    class_names, num_classes = cp["class_names"], cp["num_classes"]
    model = CNN(num_classes=num_classes)
    model.load_state_dict(cp["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    # Store in global state dictionary
    ml_models["model"] = model
    ml_models["class_names"] = class_names

    yield

    # Cleanup on shutdown
    ml_models.clear()


## --- FAST API APP ---- ## 

app = FastAPI(
    title="Intel cnn inference app",
    version="0.0.1",
    lifespan=lifespan
)

# Enable CORS for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows local file:// origins & external frontend apps
    allow_credentials=True,
    allow_methods=["*"],  # Allows GET, POST, OPTIONS, etc.
    allow_headers=["*"],
)

## -- ENDPOINTs --##

@app.get('/')
def index():
    # return {
    #     "msg":"HI IM WORKING"
    # }
    return FileResponse("index.html")

@app.post("/pred")
async def pred(file:UploadFile =File()):
    """ will take an image
    will give you :
        - first prediction "with highest confidence"
        - condidence
        - top 3 predictions 
    """

    # img validation and error handling 
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File uploaded must be an image."
        )
        # else go ahead 
    try:
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file."
        )

    image_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
    # chaining is better than : 
        # image_tensor = eval_transform(image)
        # image_tensor = image_tensor.unsqueeze(0)
        # image_tensor = image_tensor.to(DEVICE)

    # Predict
    model = ml_models["model"]
    class_names = ml_models["class_names"]
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    # extracting top preds 
    top_probs, top_indices = torch.topk(probabilities, k=3)

    top_predictions = []
    # appending data to prepare for response 
    for probability, index in zip(top_probs[0], top_indices[0]):
        top_predictions.append({
            "class": class_names[index.item()],
            "confidence": round(probability.item() * 100, 2)
        })
    ## RESPONSE @JSON
    return {
        "prediction": top_predictions[0]["class"],
        "confidence": top_predictions[0]["confidence"],
        "top3": top_predictions
    }

#### uvicorn app:app --reload ####