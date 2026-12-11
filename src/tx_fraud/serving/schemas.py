from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    TransactionID: int = Field(..., ge=0)
    TransactionDT: int = Field(..., ge=0)
    TransactionAmt: float = Field(..., gt=0.0)
    ProductCD: str = Field(..., min_length=1)

    card1: float | None = None
    card2: float | None = None
    card3: float | None = None
    card5: float | None = None
    addr1: float | None = None
    addr2: float | None = None
    dist1: float | None = None
    dist2: float | None = None

    card4: str | None = None
    card6: str | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None

    DeviceType: str | None = None
    DeviceInfo: str | None = None

    C1: float | None = None
    C2: float | None = None
    C3: float | None = None
    C4: float | None = None
    C5: float | None = None
    C6: float | None = None
    C7: float | None = None
    C8: float | None = None
    C9: float | None = None
    C10: float | None = None
    C11: float | None = None
    C12: float | None = None
    C13: float | None = None
    C14: float | None = None

    D1: float | None = None
    D2: float | None = None
    D3: float | None = None
    D4: float | None = None
    D10: float | None = None
    D15: float | None = None

    M1: str | bool | None = None
    M2: str | bool | None = None
    M3: str | bool | None = None
    M4: str | None = None
    M5: str | bool | None = None
    M6: str | bool | None = None
    M7: str | bool | None = None
    M8: str | bool | None = None
    M9: str | bool | None = None

    id_01: float | None = None
    id_02: float | None = None
    id_05: float | None = None
    id_06: float | None = None
    id_11: float | None = None
    id_12: str | None = None
    id_13: float | None = None
    id_15: str | None = None
    id_17: float | None = None
    id_19: float | None = None
    id_20: float | None = None
    id_31: str | None = None


class ScoreResponse(BaseModel):
    transaction_id: int
    entity_id: str
    champion_score: float
    decision: str
    threshold: float
    shadow_scheduled: bool
    latency_ms: float
