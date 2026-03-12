from fastapi import FastAPI


from api.endpoint import image_endpoint, image_endpoint2

app = FastAPI()


@app.get("/")
def read_root():
    return {"message": "Welcome to the Emotion Detection API"}

    

app.include_router(image_endpoint.router)
app.include_router(image_endpoint2.router)


