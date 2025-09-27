from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
from app.services.email_topic_inference import EmailTopicInferenceService
from app.services.email_topic_inference_with_emails import Email_to_EmailInferenceService
from app.dataclasses import Email
from app.features.factory import GENERATORS

import json

DATABASE_FILE_TOPIC = "./data/topic_keywords.json"
DATABASE_FILE_EMAIL = "./data/emails.json"

router = APIRouter()


class EmailRequest(BaseModel):
    subject: str
    body: str = None

class EmailWithTopicRequest(BaseModel):
    subject: str
    body: str
    topic: str

class EmailClassificationResponse(BaseModel):
    predicted_topic: str
    topic_scores: Dict[str, float]
    features: Dict[str, Any]
    available_topics: List[str]
    
class Email_to_EmailClassificationResponse(BaseModel):
    predicted_email: str
    email_scores: Dict[str, float]
    features: Dict[str, Any]
    available_emails: List[str]

class EmailAddResponse(BaseModel):
    message: str
    email_id: int
    
class Newtopic(BaseModel):
    title: str
    description: str = None
    
class EmailsToCompare(BaseModel):
    subject: str
    body: str = None
    

@router.post("/emails-by-topics/classify", response_model=EmailClassificationResponse)
async def classify_email_by_topic(request: EmailRequest):
    try:
        inference_service = EmailTopicInferenceService()
        email = Email(subject=request.subject, body=request.body)
        result = inference_service.classify_email(email)
        
        return EmailClassificationResponse(
            predicted_topic=result["predicted_topic"],
            topic_scores=result["topic_scores"],
            features=result["features"],
            available_topics=result["available_topics"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
@router.post("/emails-by-email/classify", response_model=Email_to_EmailClassificationResponse)
async def classify_email_by_email(request: EmailRequest):
    try:
        inference_service = Email_to_EmailInferenceService()
        email = Email(subject = request.subject, body = request.body)
        result = inference_service.classify_email(email)
        
        return Email_to_EmailClassificationResponse(
            predicted_email=result["predicted_email"],
            email_scores=result["email_scores"],
            features=result["features"],
            available_emails=result["available_emails"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/topics")
async def topics():
    """Get available email topics to see"""
    inference_service = EmailTopicInferenceService()
    info = inference_service.get_pipeline_info()
    return {"topics": info["available_topics"]}

@router.get("/pipeline/info") 
async def pipeline_info():
    inference_service = EmailTopicInferenceService()
    return inference_service.get_pipeline_info()
    
@router.get("/features")
async def features():
    return str(GENERATORS.keys())

@router.post("/topic")
async def create_newtopics(newtopic: Newtopic):
    newtopics = read_newtopics_from_db()
    newtopics[newtopic.title] = {"description": newtopic.description}
    store_topics_to_db(newtopics)
    return newtopic

@router.post("/emails") 
async def create_email(email_request: EmailsToCompare):
    new_emails = read_newemail_from_db()
    new_emails[email_request.subject] = {"description": email_request.body}
    store_email_to_db(new_emails)
    return new_emails
    #store_email_to_db(new_emails)
    #new_email = read_newemail_from_db()
    #new_email.append(email_request.model_dump())
    #store_email_to_db(new_email)
    #return email_request
   
   
def read_newtopics_from_db():
    try: 
        with open(DATABASE_FILE_TOPIC,'r') as file:
            newtopics = json.load(file)
    except FileNotFoundError:
        newtopics = []
    return newtopics
    
def read_newemail_from_db():
    try: 
        with open(DATABASE_FILE_EMAIL,'r') as file:
            newemail = json.load(file)
    except FileNotFoundError:
        newemail = []
    return newemail

def store_topics_to_db(data):
    with open(DATABASE_FILE_TOPIC, 'w') as file:
        json.dump(data, file, indent=2)
        
def store_email_to_db(data):
    with open(DATABASE_FILE_EMAIL, 'w') as file:
        json.dump(data, file, indent=2)


# TODO: LAB ASSIGNMENT - Part 2 of 2  
# Create a GET endpoint at "/features" that returns information about all feature generators
# available in the system.
#
# Requirements:
# 1. Create a GET endpoint at "/features"
# 2. Import FeatureGeneratorFactory from app.features.factory
# 3. Use FeatureGeneratorFactory.get_available_generators() to get generator info
# 4. Return a JSON response with the available generators and their feature names
# 5. Handle any exceptions with appropriate HTTP error responses
#
# Expected response format:
# {
#   "available_generators": [
#     {
#       "name": "spam",
#       "features": ["has_spam_words"]
#     },
#     ...
#   ]
# }
#
# Hint: Look at the existing endpoints above for patterns on error handling
# Hint: You may need to instantiate generators to get their feature names

