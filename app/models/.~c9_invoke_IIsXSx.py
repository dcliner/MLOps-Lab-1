import os
import json
import math
from typing import Dict, Any, List

class EmailClassifierModel:
    """Simple rule-based email classifier model"""
    
    def __init__(self):
        self.email_data = self._load_email_data()
        self.emails = list(self.email_data.keys())
    
    def _load_email_data(self) -> Dict[str, Dict[str, Any]]:
        """Load email data from data/emails.json"""
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'emails.json')
        with open(data_file, 'r') as f:
            return json.load(f)
    
    def predict(self, features: Dict[str, Any]) -> str:
        """Classify email into one of the emails using feature similarity"""
        scores = {}
        
        # Calculate similarity scores for each topic based on features
        for email in self.emails:
            score = self._calculate_email_score(features, email)
            scores[email] = score
        
        return max(scores, key=scores.get)
    
    def get_email_scores(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Get classification scores for all emails"""
        scores = {}
        
        for email in self.emails:
            score = self._calculate_email_score(features, email)
            scores[email] = float(score)
        
        return scores
    
    def _calculate__emailscore(self, features: Dict[str, Any], topic: str) -> float:
        """Calculate similarity score based on length difference"""
        # Get email embedding from features
        email_embedding = features.get("email_embeddings_average_embedding", 0.0)
        
        # Get topic description and create embedding (description length as embedding)
        topic_description = self.topic_data[topic]['description']
        topic_embedding = float(len(topic_description))
        
        # Calculate similarity based on inverse distance
        # Smaller distance = higher similarity
        distance = abs(email_embedding - topic_embedding)
        
        # Normalize to 0-1 range using exponential decay
        # e^(-distance/scale) gives values between 0 and 1
        scale = 50.0  # Adjust this to control how quickly similarity drops with distance
        similarity = math.exp(-distance / scale)
        
        return similarity
    
    def get_topic_description(self, topic: str) -> str:
        """Get description for a specific topic"""
        return self.topic_data[topic]['description']
    
    def get_all_topics_with_descriptions(self) -> Dict[str, str]:
        """Get all topics with their descriptions"""
        return {topic: self.get_topic_description(topic) for topic in self.topics}