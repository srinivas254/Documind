from pydantic import BaseModel

class UploadDocumentResponse(BaseModel):
    message: str
    id: str
    filename: str
    file_type: str
    file_size: int
    chunks_count: int
    uploaded_at: str

class UserResponse(BaseModel):
    answer: str
