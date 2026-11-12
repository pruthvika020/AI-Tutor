from pydantic import BaseModel, Field

class TextRequest(BaseModel):
    topic: str = Field(..., description="The topic for which the text is requested.", example="Neural Networks")
    course: str = Field(..., description="The subject related to the topic.", example="Deep Learning")
    student_level: str = Field(..., description="The educational level of the student", example="beginner")
    