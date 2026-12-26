from pydantic import BaseModel


class TestoInput(BaseModel):
    text: str


class PredizioneOutput(BaseModel):
    label: str
    score: float
