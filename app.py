import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os
import io
import time
import cv2

# Local imports
from core.db_manager import init_db, get_or_create_player, save_session, get_player_sessions
from core.image_processing import preprocess_image, find_impacts, calculate_zones, generate_heatmap
from core.recommendation_engine_ml import build_recommendations
from core.report_generator import generate_report_bytes

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Paddle Impact Pro",
    page_icon="🏓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Database
try:
    init_db()
except Exception as e:
    st.error(f"Failed to initialize Database. {e}")

# --- CSS INJECTION ---
def inject_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        .stApp {
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
            color: #ffffff;
        }
        .sidebar .sidebar-content {
            background-color: rgba(15, 31, 21, 0.8) !important;
            backdrop-filter: blur(10px);
            color: #d1e8d8;
        }
        .metric-card, .action-card {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            color: white;
            margin-bottom: 10px;
        }
        .metric-card { text-align: center; }
        .zone-card-sweet { border-left: 5px solid #2ecc71; }
        .zone-card-surround { border-left: 5px solid #f39c12; }
        .zone-card-edge { border-left: 5px solid #e74c3c; }
        .priority-HIGH { border-left: 5px solid #ff4b4b; }
        .priority-MEDIUM { border-left: 5px solid #ffa500; }
        .priority-LOW { border-left: 5px solid #00d4ff; }
        h1, h2, h3, h4 { color: #00d4ff !important; }
        </style>
    """, unsafe_allow_html=True)

inject_css()

# --- STATE MANAGEMENT ---
if 'app_state' not in st.session_state:
    st.session_state.app_state = 'landing'  # landing, sweet_spot_select, report
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []
if 'processed_images' not in st.session_state:
    st.session_state.processed_images = []
if 'all_hits' not in st.session_state:
    st.session_state.all_hits = []
if 'sweet_spot' not in st.session_state:
    st.session_state.sweet_spot = None
if 'img_dims' not in st.session_state:
    st.session_state.img_dims = (800, 600)
if 'session_stats' not in st.session_state:
    st.session_state.session_stats = None
if 'player_id' not in st.session_state:
    st.session_state.player_id = None
if 'player_name' not in st.session_state:
    st.session_state.player_name = None
# TC-03: Paddle metadata stored in session so tests can inspect it without Streamlit running
if 'paddle_metadata' not in st.session_state:
    st.session_state.paddle_metadata = {}

def reset_session():
    st.session_state.app_state = 'landing'
    st.session_state.uploaded_files = []
    st.session_state.processed_images = []
    st.session_state.all_hits = []
    st.session_state.sweet_spot = None
    st.session_state.session_stats = None
    
# --- SIDEBAR ---
with st.sidebar:
    st.title("🏓 Pro Analyzer")
    
    # 1. Player Profile Section
    st.header("👤 Player Profile")
    if st.session_state.player_id is None:
        player_name_input = st.text_input(
            "Enter Name to Login/Register",
            key="player_name_input"
        )
        # TC-04: inline validation placeholder — displayed immediately below the input
        name_error_slot = st.empty()
        if st.button("Access Profile", key="btn_access_profile"):
            if player_name_input and player_name_input.strip():
                player = get_or_create_player(player_name_input.strip())
                st.session_state.player_id = player['id']
                st.session_state.player_name = player['name']
                st.rerun()
            else:
                # TC-04: inline error rendered directly under the field
                name_error_slot.error("⚠️ Player name cannot be empty. Please enter your name.")
    else:
        st.success(f"Welcome back, {st.session_state.player_name}")
        if st.button("View Profile History"):
            st.session_state.app_state = 'profile_view'
            
        if st.button("Logout"):
            st.session_state.player_id = None
            st.session_state.player_name = None
            reset_session()
            st.rerun()
    
    st.markdown("---")
    
    # 2. File Upload
    st.header("📸 Image Upload")
    uploaded_file = st.file_uploader("Upload Paddle Image (JPG, PNG)", 
                                    type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file:
        st.session_state.uploaded_files = [uploaded_file]
    else:
        st.session_state.uploaded_files = []

        
    st.markdown("---")
    
    # 3. Session Info
    st.header("🏏 Session Info")
    bat_type = st.selectbox(
        "Bat Type",
        ["Standard", "Carbon Fibre", "Wood", "Composite"],
        key="meta_bat_type"
    )
    stroke_type = st.selectbox(
        "Stroke Type",
        ["Forehand", "Backhand", "Mixed", "Serve"],
        key="meta_stroke_type"
    )

    with st.expander("🛠️ Advanced Settings", expanded=False):
        bat_weight = st.slider(
            "Bat Weight (oz)",
            min_value=6.0, max_value=12.0, value=8.0, step=0.1,
            key="meta_bat_weight"
        )
        
        st.markdown("### ⚙️ Detection Settings")
        min_area = st.slider("Min Impact Area", 5, 50, 10)
        smoothing = st.slider("Heatmap Smoothing (σ)", 0.01, 0.5, 0.1)

    # TC-03: Persist metadata into session_state every render so tests can inspect it
    st.session_state.paddle_metadata = {
        'bat_type': bat_type,
        'bat_weight': bat_weight,
        'stroke_type': stroke_type,
    }
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Analyze", type="primary"):
            if st.session_state.uploaded_files:
                with st.spinner("Initializing AI Vision Engine..."):
                    # Process images with progress
                    all_hits = []
                    processed = []
                    total_files = len(st.session_state.uploaded_files)
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, f in enumerate(st.session_state.uploaded_files):
                        progress_bar.progress(0.1, text=f"Processing image {idx+1}/{total_files}: Reading file...")
                        img_bytes = f.read()
                        time.sleep(0.4)

                        # TC-01 / TC-02: surface format and corruption errors as ui banners
                        try:
                            progress_bar.progress(0.3, text=f"Processing image {idx+1}/{total_files}: Separating foreground...")
                            cropped, gray, mask, orig = preprocess_image(img_bytes)
                            time.sleep(0.5)
                        except ValueError as img_err:
                            err_text = str(img_err).lower()
                            if "unsupported format" in err_text:
                                st.error(
                                    f"❌ **Unsupported file format** — '{f.name}' could not be opened. "
                                    "Please upload a JPG or PNG image."
                                )
                            elif "invalid image file" in err_text:
                                st.error(
                                    f"❌ **Invalid image file** — '{f.name}' appears to be corrupt or "
                                    "truncated. Please try a different file."
                                )
                            else:
                                st.error(f"❌ Image processing error: {img_err}")
                            progress_bar.empty()
                            st.stop()

                        if stroke_type == "Backhand":
                            cropped = cv2.flip(cropped, 1)
                            gray = cv2.flip(gray, 1)
                            mask = cv2.flip(mask, 1)
                            orig = cv2.flip(orig, 1)

                        progress_bar.progress(0.6, text=f"Processing image {idx+1}/{total_files}: Finding impacts...")
                        hits = find_impacts(gray, mask, min_area)
                        time.sleep(0.5)

                        all_hits.extend(hits)
                        processed.append({'img': cropped, 'hits': hits})
                        
                        # Just grab dims of first image to set standard canvas
                        if len(processed) == 1:
                            st.session_state.img_dims = (cropped.shape[1], cropped.shape[0])
                            
                        # Update progress
                        progress_bar.progress(0.9, text=f"Processing image {idx+1}/{total_files}: Finalizing...")
                        time.sleep(0.4)
                        
                    progress_bar.progress(1.0, text="Aggregation Complete!")
                    time.sleep(0.5)
                    progress_bar.empty()
                            
                    st.session_state.all_hits = all_hits
                    st.session_state.processed_images = processed
                    st.session_state.app_state = 'sweet_spot_select'
            else:
                st.error("Please upload an image first")
    with col2:
        if st.button("🔄 Reset"):
            reset_session()
            st.rerun()


# --- HELPER UI RENDERERS ---

def render_landing():
    st.title("Welcome to Paddle Impact Pro Analyzer 🏓")
    st.markdown("Understand exactly where the ball strikes your paddle. Upload your images to generated automated heatmaps and get AI recommendations.")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("1️⃣ Upload Image via Sidebar")
    with col2:
        st.warning("2️⃣ Target the Sweet Spot")
    with col3:
        st.success("3️⃣ Review Analytics & Feedback")
    with col4:
        st.error("4️⃣ Track Improvements Over Time")
        
    st.markdown("---")
    st.subheader("Key Features")
    st.markdown("""
    * **Automated CV Detection**: Finds and aggregates paddle impacts accurately.
    * **Interactive Sweet Spot**: Drag the crosshair to map impacts to concentric distance zones.
    * **Hybrid ML Recommendations**: Customised action plans based on a trained Random Forest model.
    * **Double-Tier Reports**: Easy-to-read Summary vs In-depth Data Analytics.
    * **Player Profiles**: Compare sessions over time to measure growth.
    """)

def render_sweet_spot_selector():
    st.title("🎯 Step 1: Set Your Sweet Spot")
    st.markdown("Fine-tune the center of your paddle. This impacts how the zones are calculated.")
    
    w, h = st.session_state.img_dims
    
    # Weight calibration logic: Heavier bat might shift sweet spot slightly up towards handle (assuming handle at bottom)
    # This is rough simulation UX
    weight_offset = (bat_weight - 8.0) * 10
    default_x = int(w/2)
    default_y = int(h/2 - weight_offset)
    
    col_img, col_ctrl = st.columns([2, 1])
    
    with col_ctrl:
        st.subheader("Coordinates")
        x_coord = st.slider("X Position", 0, w, default_x)
        y_coord = st.slider("Y Position", 0, h, default_y)
        st.session_state.sweet_spot = (x_coord, y_coord)
        
        st.markdown(f"**Current:** ({x_coord}, {y_coord})")
        
        if st.button("Generate Final Report ✅", type="primary"):
            with st.spinner("Generating analytics and recommendations..."):
                stats, distances, zone_colors = calculate_zones(
                    st.session_state.all_hits, w, h, st.session_state.sweet_spot
                )
                
                # Get ML recommendations
                recs = build_recommendations(stats, bat_weight)
                
                st.session_state.session_stats = {
                    'stats': stats,
                    'distances': distances,
                    'zone_colors': zone_colors,
                    'recs': recs,
                    'bat_type': bat_type,
                    'bat_weight': bat_weight,
                    'stroke_type': stroke_type
                }
                
                # Save to DB if logged in
                if st.session_state.player_id:
                    save_session(st.session_state.player_id, {
                        'bat_type': bat_type,
                        'bat_weight': bat_weight,
                        'stroke_type': stroke_type,
                        'total_hits': stats['total'],
                        'sweet_spot_percent': stats['sweet_pct'],
                        'surrounding_percent': stats['surround_pct'],
                        'edge_percent': stats['edge_pct'],
                        'accuracy': stats['accuracy'],
                        'consistency': stats['consistency'],
                        'recommendation_category': recs[0]['title'] if recs else "",
                        'recommendation_action': recs[0]['action'] if recs else ""
                    })
                
                st.session_state.app_state = 'report'
                st.rerun()

    with col_img:
        if st.session_state.processed_images:
            # Use the first image for rendering preview
            base_img = st.session_state.processed_images[0]['img'].copy()
            
            # Simple Matplotlib proxy for preview
            fig, ax = plt.subplots(figsize=(6, 8))
            ax.imshow(cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB))
            
            # Draw hits
            hits = st.session_state.all_hits
            if hits:
                hx = [h[0] for h in hits]
                hy = [h[1] for h in hits]
                
                # Draw hits as small dots instead of large ball shapes
                ax.scatter(hx, hy, c='cyan', s=40, alpha=0.8, label='Impacts')
            
            # Draw zones
            max_dist = np.sqrt((w/2)**2 + (h/2)**2)
            c1 = plt.Circle(st.session_state.sweet_spot, 0.28*max_dist, color='green', fill=False, linewidth=2)
            c2 = plt.Circle(st.session_state.sweet_spot, 0.58*max_dist, color='orange', fill=False, linewidth=1.5)
            ax.add_patch(c1)
            ax.add_patch(c2)
            
            # Golden Star
            ax.plot(*st.session_state.sweet_spot, marker='*', color='gold', markersize=20)
            
            ax.axis('off')
            st.pyplot(fig)

def render_report():
    st.title("📊 Analysis Report")
    
    if st.session_state.player_name:
        st.subheader(f"Session for: {st.session_state.player_name}")
        
    tab_basic, tab_adv, tab_export = st.tabs(["📋 Basic Report", "📈 Advanced Analytics", "📤 Export"])
    
    stats = st.session_state.session_stats['stats']
    recs = st.session_state.session_stats['recs']
    w, h = st.session_state.img_dims
    
    with tab_basic:
        # Grade Logic
        grade = "A"
        if stats['accuracy'] < 50: grade = "D"
        elif stats['accuracy'] < 70: grade = "C"
        elif stats['accuracy'] < 85: grade = "B"
        
        st.markdown(f"## Overall Grade: **{grade}**")
        
        if st.session_state.session_stats.get('stroke_type') == 'Mixed':
            st.warning("⚠️ Flagged for reduced accuracy: Mixed stroke type selected (no transformation applied).")
            
        
        # Metrics Row
        # Consistency is only meaningful after >1 session (needs a baseline to compare against)
        past_sessions_for_check = get_player_sessions(st.session_state.player_id) if st.session_state.player_id else []
        is_first_session = len(past_sessions_for_check) <= 1

        # Cross-session consistency: measures how stable the player's accuracy is across sessions.
        # Lower std deviation across sessions = more consistent player = higher score.
        cross_session_consistency = None
        if not is_first_session and len(past_sessions_for_check) >= 2:
            accuracies = [s['accuracy'] for s in past_sessions_for_check if s.get('accuracy') is not None]
            if len(accuracies) >= 2:
                std_acc = np.std(accuracies)
                # std of 0 -> score 100 (perfectly consistent), std of 50 -> score 0
                cross_session_consistency = round(max(0.0, min(100.0, 100.0 * (1 - std_acc / 50.0))), 1)

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Sweet Spot", f"{stats['sweet_pct']:.1f}%", f"{stats.get('sweet_count', 0)} hits", delta_color="off")
        col2.metric("Surrounding", f"{stats['surround_pct']:.1f}%", f"{stats.get('surround_count', 0)} hits", delta_color="off")
        col3.metric("Edge Hits", f"{stats['edge_pct']:.1f}%", f"{stats.get('edge_count', 0)} hits", delta_color="off")
        col4.metric("Accuracy", f"{stats['accuracy']:.1f}/100")
        if is_first_session:
            col5.metric("Consistency", "--", help="Consistency tracking requires more than one session. Play again to see this score evolve.")
        else:
            col5.metric("Consistency", f"{cross_session_consistency}/100",
                        help=f"Based on accuracy stability across {len(past_sessions_for_check)} sessions.")
        
        st.markdown("---")
        st.subheader("Progress Tracker")
        if st.session_state.player_id:
            past_sessions = get_player_sessions(st.session_state.player_id)
            if len(past_sessions) > 1:
                df_history = pd.DataFrame(past_sessions)
                fig_trend = px.line(df_history, x='timestamp', y='accuracy', title='Accuracy Trend', markers=True)
                fig_trend.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Play more sessions to see your improvement graph here!")
        else:
            st.info("Log in to track your improvement over time.")
            
        st.markdown("---")
        st.subheader("Your Personalized Tips")
        for rec in recs:
            st.markdown(f"""
            <div class='action-card priority-{rec['priority']}'>
                <h4>{rec['title']}</h4>
                <p><strong>Action:</strong> {rec['action']}</p>
                <small style="color: rgba(255,255,255,0.7);">Source: {rec.get('source', 'Engine')}</small>
            </div>
            """, unsafe_allow_html=True)
            
    with tab_adv:
        # Section 1: Top-level Gauges
        st.markdown("<h3 style='text-align: center; color: #00d4ff; padding: 10px 0;'>🎯 Performance Gauges</h3>", unsafe_allow_html=True)
        gauge_col1, gauge_col2 = st.columns(2)
        
        with gauge_col1:
            fig_g1 = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = stats['accuracy'],
                title = {'text': "Accuracy", 'font': {'color': 'white', 'size': 24}},
                gauge = {'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                         'bar': {'color': "#2ecc71"},
                         'bgcolor': "white",
                         'borderwidth': 2,
                         'bordercolor': "gray",
                         'steps' : [
                             {'range': [0, 50], 'color': "rgba(231, 76, 60, 0.3)"},
                             {'range': [50, 80], 'color': "rgba(243, 156, 18, 0.3)"},
                             {'range': [80, 100], 'color': "rgba(46, 204, 113, 0.3)"}]}
            ))
            fig_g1.update_layout(height=350, margin=dict(t=50, b=0, l=0, r=0), paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white', size=18))
            st.plotly_chart(fig_g1, use_container_width=True)
            
        with gauge_col2:
            if is_first_session:
                st.info("📊 **Consistency Gauge** — Not available for your first session. Complete another analysis to unlock this metric.", icon="ℹ️")
            else:
                fig_g2 = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = cross_session_consistency,
                    title = {'text': f"Consistency ({len(past_sessions_for_check)} sessions)", 'font': {'color': 'white', 'size': 20}},
                    gauge = {'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                             'bar': {'color': "#3498db"},
                             'bgcolor': "white",
                             'borderwidth': 2,
                             'bordercolor': "gray",
                             'steps' : [
                                 {'range': [0, 50], 'color': "rgba(231, 76, 60, 0.3)"},
                                 {'range': [50, 80], 'color': "rgba(243, 156, 18, 0.3)"},
                                 {'range': [80, 100], 'color': "rgba(52, 152, 219, 0.3)"}]}
                ))
                fig_g2.update_layout(height=350, margin=dict(t=50, b=0, l=0, r=0), paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white', size=18))
                st.plotly_chart(fig_g2, use_container_width=True)

        st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
        
        # Section 2: Visual Impact Maps
        st.markdown("<h3 style='text-align: center; color: #00d4ff; padding: 10px 0;'>🗺️ Visual Impact Maps</h3>", unsafe_allow_html=True)
        map_col1, map_col2 = st.columns(2)
        
        with map_col1:
            st.markdown("<h4 style='text-align: center; color: white; margin-bottom: 5px;'>Impact Heatmap</h4>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #a0a0a0; font-size: 14px;'>Density of paddle hits</p>", unsafe_allow_html=True)
            kde_map = generate_heatmap(st.session_state.all_hits, w, h, 0.1) # Used fixed sigma for now given the issue passing smoothing dynamically here
            
            fig_hm, ax_hm = plt.subplots(figsize=(6, 8))
            base_img = st.session_state.processed_images[0]['img']
            ax_hm.imshow(cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB))
            if kde_map.max() > 0:
                ax_hm.imshow(kde_map, cmap='jet', alpha=0.5)
            ax_hm.axis('off')
            fig_hm.patch.set_alpha(0) # setting transparent
            st.pyplot(fig_hm)
            
        with map_col2:
            st.markdown("<h4 style='text-align: center; color: white; margin-bottom: 5px;'>Ideal Hit Zone</h4>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; color: #a0a0a0; font-size: 14px;'>Aim for the glowing center area for maximum power and accuracy</p>", unsafe_allow_html=True)
            if st.session_state.processed_images:
                # Use the provided image to show the ideal hit zone (draw sweet spot circles)
                ideal_base = st.session_state.processed_images[0]['img'].copy()
                fig_ideal, ax_ideal = plt.subplots(figsize=(6, 8))
                ax_ideal.imshow(cv2.cvtColor(ideal_base, cv2.COLOR_BGR2RGB))
                
                # Draw ideal zone target ignoring actual hits
                max_d = np.sqrt((w/2)**2 + (h/2)**2)
                cx, cy = st.session_state.sweet_spot
                c_ideal1 = plt.Circle((cx, cy), 0.28*max_d, color='#2ecc71', fill=True, alpha=0.4, linewidth=2)
                c_ideal2 = plt.Circle((cx, cy), 0.58*max_d, color='#f39c12', fill=False, linewidth=2, linestyle='--')
                ax_ideal.add_patch(c_ideal1)
                ax_ideal.add_patch(c_ideal2)
                ax_ideal.plot(cx, cy, marker='+', color='white', markersize=15, markeredgewidth=3)
                ax_ideal.axis('off')
                fig_ideal.patch.set_alpha(0)
                st.pyplot(fig_ideal)

        st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
        
        # Section 3: Distributions & Radar
        st.markdown("<h3 style='text-align: center; color: #00d4ff; padding: 10px 0;'>📊 Zone Analysis & Distribution</h3>", unsafe_allow_html=True)
        dist_col1, dist_col2 = st.columns(2)
        
        with dist_col1:
            st.markdown("<h4 style='text-align: center; color: white;'>Performance Radial</h4>", unsafe_allow_html=True)
            # Radar chart
            # Exclude Consistency axis for first-session users (no baseline yet)
            if is_first_session:
                categories = ['Sweet Spot', 'Accuracy', 'Surrounding', 'Edge Reverse']
                edge_rev = 100 - stats['edge_pct']
                radar_values = [stats['sweet_pct'], stats['accuracy'], stats['surround_pct'], edge_rev]
            else:
                categories = ['Sweet Spot', 'Accuracy', 'Consistency', 'Surrounding', 'Edge Reverse']
                edge_rev = 100 - stats['edge_pct']
                radar_values = [stats['sweet_pct'], stats['accuracy'], cross_session_consistency, stats['surround_pct'], edge_rev]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                  r=radar_values,
                  theta=categories,
                  fill='toself',
                  name='Current Session',
                  line_color='#00d4ff'
            ))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
            
        with dist_col2:
            st.markdown("<h4 style='text-align: center; color: white;'>Hit Zone Distribution</h4>", unsafe_allow_html=True)
            labels = ['Sweet Spot', 'Surrounding', 'Edge']
            values = [stats['sweet_pct'], stats['surround_pct'], stats['edge_pct']]
            colors = ['#2ecc71', '#f39c12', '#e74c3c']
            fig_pie = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.4)])
            fig_pie.update_traces(hoverinfo='label+percent', textinfo='percent+label', textfont_size=16, marker=dict(colors=colors, line=dict(color='#000000', width=2)))
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'), margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1);'>", unsafe_allow_html=True)

        # Distance Distribution
        st.markdown("<h3 style='text-align: center; color: #00d4ff; padding: 10px 0;'>📏 Distance Analytics</h3>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #a0a0a0; font-size: 15px;'>This histogram shows the spread of your impacts. A tighter, taller curve near 0 indicates better consistency.</p>", unsafe_allow_html=True)
        distances = st.session_state.session_stats['distances']
        df_dist = pd.DataFrame(distances, columns=['Distance'])
        fig_hist = px.histogram(df_dist, x='Distance', nbins=20, color_discrete_sequence=['#3498db'])
        fig_hist.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)', 
            font=dict(color='white'),
            xaxis_title="Distance from Sweet Spot (px)",
            yaxis_title="Number of Hits",
            margin=dict(t=20, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_hist, use_container_width=True)


    with tab_export:
        st.subheader("Export Session Data")
        
        # Generate CSV bytes
        if st.session_state.all_hits:
            csv_df = pd.DataFrame(st.session_state.all_hits, columns=['X', 'Y'])
            csv_df['Distance'] = st.session_state.session_stats['distances']
            csv_df['Zone_Color'] = st.session_state.session_stats['zone_colors']
            csv_str = csv_df.to_csv(index=False)
            
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download Impact Data (CSV)",
                    data=csv_str,
                    file_name="paddle_impacts.csv",
                    mime="text/csv"
                )
            
            with col2:
                from datetime import datetime
                if st.button("Generate PDF Report", key="btn_generate_pdf"):
                    with st.spinner("Building styled PDF report ..."):
                        try:
                            past_sessions_pdf = (
                                get_player_sessions(st.session_state.player_id)
                                if st.session_state.player_id else []
                            )
                            pdf_bytes = generate_report_bytes(
                                session_stats    = st.session_state.session_stats,
                                all_hits         = st.session_state.all_hits,
                                processed_images = st.session_state.processed_images,
                                sweet_spot       = st.session_state.sweet_spot,
                                img_dims         = st.session_state.img_dims,
                                player_name      = st.session_state.player_name,
                                past_sessions    = past_sessions_pdf,
                            )
                            st.success("Report ready! Click below to download.")
                            st.download_button(
                                label     = "Download PDF Report",
                                data      = pdf_bytes,
                                file_name = "paddle_report_%s.pdf" % datetime.now().strftime("%Y%m%d_%H%M"),
                                mime      = "application/pdf",
                                key       = "pdf_download_button",
                            )
                        except Exception as e:
                            st.error("Failed to generate PDF: %s" % e)




def render_profile_view():
    st.title(f"👤 Player Profile Overview")
    if st.button("⬅️ Back to Analysis"):
        st.session_state.app_state = 'landing'
        st.rerun()
        
    sessions = get_player_sessions(st.session_state.player_id)
    if not sessions:
        st.info("No recorded sessions yet. Analyze an image to populate history.")
        return
        
    df_sessions = pd.DataFrame(sessions)
    st.subheader(f"Total Sessions Played: {len(sessions)}")
    
    # Trend line for accuracy
    fig = px.line(df_sessions, x='timestamp', y=['accuracy', 'consistency'], 
                  title="Performance Trends Over Time",
                  labels={"value": "Score (0-100)", "timestamp": "Date"})
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Recent Sessions Log")
    st.dataframe(df_sessions[['timestamp', 'bat_type', 'bat_weight', 'sweet_spot_percent', 'accuracy', 'consistency', 'recommendation_category']])

# --- MAIN ROUTING ---
if st.session_state.app_state == 'landing':
    render_landing()
elif st.session_state.app_state == 'sweet_spot_select':
    render_sweet_spot_selector()
elif st.session_state.app_state == 'report':
    render_report()
elif st.session_state.app_state == 'profile_view':
    render_profile_view()

