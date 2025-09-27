import os
import json
import math
from typing import Dict, Any, List

class EmailClassifierModelWithEmails:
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
    
    def _calculate_email_score(self, features: Dict[str, Any], email: str) -> float:
        """Calculate similarity score based on length difference"""
        # Get email embedding from features
        email_embedding = features.get("email_embeddings_average_embedding", 0.0)
        
        # Get email description and create embedding (description length as embedding)
        email_to_use_description = self.email_data[email]['description']
        email_to_use_embedding = float(len(email_to_use_description))
        
        # Calculate similarity based on inverse distance
        # Smaller distance = higher similarity
        distance = abs(email_embedding - email_to_use_embedding)
        
        # Normalize to 0-1 range using exponential decay
        # e^(-distance/scale) gives values between 0 and 1
        scale = 50.0  # Adjust this to control how quickly similarity drops with distance
        similarity = math.exp(-distance / scale)
        
        return similarity
    
    def get_email_description(self, email: str) -> str:
        """Get description for a specific email"""
        return self.email_data[email]['description']
    
    def get_all_email_with_descriptions(self) -> Dict[str, str]:
        """Get all emails with their descriptions"""
        return {email: self.get_email_description(email) for email in self.emails}