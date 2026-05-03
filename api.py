from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import base64
import json
import cv2

# Local imports
from core.db_manager import (
    init_db, get_or_create_player, save_session, get_player_sessions, 
    get_all_players, get_player, update_player, delete_player, 
    delete_session, get_player_stats_summary
)
from core.image_processing import preprocess_image, find_impacts, calculate_zones, generate_heatmap
from core.recommendation_engine_ml import build_recommendations
from core.report_generator import generate_report_bytes

app = FastAPI(
    title="Paddle Impact Pro API",
    description="API for Paddle Impact Pro Analyzer",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount UI static files if directory exists
import os
if os.path.exists("ui"):
    app.mount("/ui", StaticFiles(directory="ui"), name="ui")

# Initialize Database on startup
@app.on_event("startup")
def startup_event():
    try:
        init_db()
    except Exception as e:
        print(f"Failed to initialize database: {e}")

# --- Pydantic Models ---

class PlayerCreate(BaseModel):
    name: str
    email: Optional[str] = ""

class PlayerUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None

class SweetSpotSelect(BaseModel):
    hits: List[List[int]]
    img_width: int
    img_height: int
    sweet_spot: List[int]
    bat_weight: float = 8.0
    stroke_type: str = "Forehand"
    bat_type: str = "Standard"

class SessionSave(BaseModel):
    player_id: int
    bat_type: Optional[str] = "Standard"
    bat_weight: Optional[float] = 8.0
    stroke_type: Optional[str] = "Forehand"
    total_hits: int
    sweet_spot_percent: float
    surrounding_percent: float
    edge_percent: float
    accuracy: float
    consistency: float
    recommendation_category: Optional[str] = ""
    recommendation_action: Optional[str] = ""

class HeatmapRequest(BaseModel):
    hits: List[List[int]]
    width: int
    height: int
    sigma: float = 0.1

class PDFReportRequest(BaseModel):
    hits: List[List[int]]
    img_width: int
    img_height: int
    sweet_spot: List[int]
    bat_weight: float = 8.0
    stroke_type: str = "Forehand"
    bat_type: str = "Standard"
    player_id: Optional[int] = None
    player_name: Optional[str] = None
    base_image_b64: Optional[str] = None

# --- Endpoints ---

@app.get("/")
def read_root():
    if os.path.exists("ui/index.html"):
        return FileResponse("ui/index.html")
    return {"message": "Welcome to Paddle Impact Pro API. Visit /docs for documentation."}

@app.post("/players")
def create_player(player: PlayerCreate):
    res = get_or_create_player(player.name, player.email)
    return {"status": "success", "player": res}

@app.get("/players")
def list_players():
    players = get_all_players()
    return {"status": "success", "players": players}

@app.get("/players/{player_id}/sessions")
def get_sessions(player_id: int):
    sessions = get_player_sessions(player_id)
    return {"status": "success", "sessions": sessions}

@app.post("/sessions")
def create_session(session: SessionSave):
    session_id = save_session(session.player_id, session.dict())
    return {"status": "success", "session_id": session_id}

@app.get("/players/{player_id}")
def get_player_info(player_id: int):
    player = get_player(player_id)
    if not player:
        raise HTTPException(status_code=404, detail="Player not found")
    return {"status": "success", "player": player}

@app.put("/players/{player_id}")
def update_player_info(player_id: int, player_data: PlayerUpdate):
    update_player(player_id, player_data.name, player_data.email)
    return {"status": "success", "message": "Player updated"}

@app.delete("/players/{player_id}")
def remove_player(player_id: int):
    delete_player(player_id)
    return {"status": "success", "message": "Player and sessions deleted"}

@app.delete("/sessions/{session_id}")
def remove_session(session_id: int):
    delete_session(session_id)
    return {"status": "success", "message": "Session deleted"}

@app.get("/players/{player_id}/summary")
def get_player_summary(player_id: int):
    summary = get_player_stats_summary(player_id)
    return {"status": "success", "summary": summary}

@app.get("/players/{player_id}/trends")
def get_player_trends(player_id: int):
    sessions = get_player_sessions(player_id)
    # Filter for trend data
    trends = [{
        "timestamp": s["timestamp"],
        "accuracy": s["accuracy"],
        "consistency": s["consistency"],
        "sweet_spot_percent": s["sweet_spot_percent"]
    } for s in sessions]
    return {"status": "success", "trends": trends[::-1]} # Return in chronological order

@app.post("/analyze/image")
async def process_image(
    file: UploadFile = File(...),
    stroke_type: str = Form("Forehand"),
    min_area: int = Form(10)
):
    try:
        image_bytes = await file.read()
        cropped, gray, mask, orig = preprocess_image(image_bytes)
        
        if stroke_type == "Backhand":
            cropped = cv2.flip(cropped, 1)
            gray = cv2.flip(gray, 1)
            mask = cv2.flip(mask, 1)
            orig = cv2.flip(orig, 1)

        hits = find_impacts(gray, mask, min_area)
        
        # Scale down for faster frontend display and transfer
        max_ui_dim = 800
        h_c, w_c = cropped.shape[:2]
        if max(h_c, w_c) > max_ui_dim:
            scale = max_ui_dim / max(h_c, w_c)
            new_w, new_h = int(w_c * scale), int(h_c * scale)
            display_img = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Scale hits
            final_hits = [[int(x * scale), int(y * scale)] for x, y in hits]
            final_dims = {"width": new_w, "height": new_h}
        else:
            display_img = cropped
            final_hits = hits
            final_dims = {"width": w_c, "height": h_c}
        
        # Convert image to base64 to return to client
        _, buffer = cv2.imencode('.jpg', display_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        cropped_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "status": "success",
            "hits": final_hits,
            "dimensions": final_dims,
            "cropped_image_base64": cropped_base64
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/images/bulk")
async def process_images_bulk(
    files: List[UploadFile] = File(...),
    stroke_type: str = Form("Forehand"),
    min_area: int = Form(10)
):
    try:
        all_hits = []
        dimensions = None
        
        for file in files:
            image_bytes = await file.read()
            cropped, gray, mask, orig = preprocess_image(image_bytes)
            
            if stroke_type == "Backhand":
                gray = cv2.flip(gray, 1)
                mask = cv2.flip(mask, 1)

            hits = find_impacts(gray, mask, min_area)
            all_hits.extend(hits)
            
            if dimensions is None:
                dimensions = {"width": cropped.shape[1], "height": cropped.shape[0]}
        
        return {
            "status": "success",
            "total_hits": len(all_hits),
            "hits": all_hits,
            "dimensions": dimensions
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/heatmap/image")
async def get_heatmap_image(data: HeatmapRequest):
    try:
        # Convert list of lists to list of tuples
        hits_tuples = [tuple(h) for h in data.hits]
        heatmap = generate_heatmap(hits_tuples, data.width, data.height, data.sigma)
        
        # Convert 0-1 float heatmap to 8-bit image
        heatmap_8bit = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET)
        
        # Add Alpha Channel for overlay mapping
        # Alpha is 0 where there is no heat, and scales up to ~180 (70% opacity) for visibility
        alpha_channel = np.clip(heatmap_8bit * 3.0, 0, 180).astype(np.uint8)
        
        b, g, r = cv2.split(heatmap_color)
        heatmap_bgra = cv2.merge((b, g, r, alpha_channel))
        
        _, buffer = cv2.imencode('.png', heatmap_bgra)
        return Response(content=buffer.tobytes(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/report")
def generate_report(data: SweetSpotSelect):
    try:
        # Convert hits list of lists to list of tuples
        hits_tuples = [tuple(h) for h in data.hits]
        sweet_spot_tuple = tuple(data.sweet_spot)
        
        stats, distances, zone_colors = calculate_zones(
            hits_tuples, data.img_width, data.img_height, sweet_spot_tuple
        )
        
        recs = build_recommendations(stats, data.bat_weight)
        
        return {
            "status": "success",
            "stats": stats,
            "distances": distances, # Can be large, maybe convert to list
            "zone_colors": zone_colors,
            "recommendations": recs
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/report/pdf")
def generate_pdf_endpoint(data: PDFReportRequest):
    try:
        hits_tuples = [tuple(h) for h in data.hits]
        sweet_spot_tuple = tuple(data.sweet_spot)
        
        stats, distances, zone_colors = calculate_zones(
            hits_tuples, data.img_width, data.img_height, sweet_spot_tuple
        )
        recs = build_recommendations(stats, data.bat_weight)
        
        session_stats = {
            "stats": stats,
            "recs": recs,
            "distances": distances,
            "zone_colors": zone_colors,
            "bat_type": data.bat_type,
            "bat_weight": data.bat_weight,
            "stroke_type": data.stroke_type,
        }
        
        base_img = None
        if data.base_image_b64:
            img_data = base64.b64decode(data.base_image_b64)
            np_arr = np.frombuffer(img_data, np.uint8)
            base_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
        processed_images = [{"img": base_img}] if base_img is not None else []
        
        past_sessions = []
        if data.player_id:
            past_sessions = get_player_sessions(data.player_id)
            
        pdf_bytes = generate_report_bytes(
            session_stats=session_stats,
            all_hits=hits_tuples,
            processed_images=processed_images,
            sweet_spot=sweet_spot_tuple,
            img_dims=(data.img_width, data.img_height),
            player_name=data.player_name or "Guest",
            past_sessions=past_sessions
        )
        
        return Response(content=pdf_bytes, media_type="application/pdf", headers={
            "Content-Disposition": 'attachment; filename="paddle_impact_report.pdf"'
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
