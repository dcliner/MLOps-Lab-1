from typing import Dict, Any
from app.models.similarity_model_using_emails import EmailClassifierModelWithEmails
from app.features.factory import FeatureGeneratorFactory
from app.dataclasses import Email

class Email_to_EmailInferenceService:
    """Service that orchestrates email topic classification using feature similarity matching"""
    
    def __init__(self):
        self.model = EmailClassifierModelWithEmails()
        self.feature_factory = FeatureGeneratorFactory()
    
    def classify_email(self, email: Email) -> Dict[str, Any]:
        """Classify an email into email bits using generated features"""
        
        # Step 1: Generate features from email
        features = self.feature_factory.generate_all_features(email)
        
        # Step 2: Classify using features
        predicted_email = self.model.predict(features)
        email_scores = self.model.get_email_scores(features)
    
        
        # Return comprehensive results
        return {
            "predicted_email": predicted_email,
            "email_scores": email_scores,
            "features": features,
            "available_emails": self.model.emails,
            "email": email
        }
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the inference pipeline"""
        return {
            "available_topics": self.model.emails,
            "topics_with_descriptions": self.model.get_all_email_with_descriptions()
        }