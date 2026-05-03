from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import threading
import logging
import os
from config import Config
from subtitle_manager import SubtitleManager

logger = logging.getLogger(__name__)

class WebServer:
    def __init__(self, subtitle_manager: SubtitleManager, config: Config = None):
        self.subtitle_manager = subtitle_manager
        self.config = config or Config()
        
        template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
        static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
        
        self.app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
        self.app.config['SECRET_KEY'] = 'obs-subtitle-secret-key'
        self.socketio = SocketIO(self.app, cors_allowed_origins="*", async_mode='threading')
        
        self.is_running = False
        self.server_thread = None
        
        self._setup_routes()
        self._setup_socketio()
        
    def _setup_routes(self):
        @self.app.route('/')
        def index():
            return render_template('subtitle.html', config=self.config)
            
        @self.app.route('/api/current')
        def get_current_subtitle():
            subtitle = self.subtitle_manager.get_current_subtitle()
            if subtitle:
                return jsonify(subtitle.to_dict())
            return jsonify(None)
            
        @self.app.route('/api/recent')
        def get_recent_subtitles():
            count = request.args.get('count', 10, type=int)
            recent = self.subtitle_manager.get_recent_subtitles(count)
            return jsonify(recent)
            
        @self.app.route('/api/clear')
        def clear_subtitles():
            self.subtitle_manager.clear_all()
            return jsonify({"status": "success"})
            
    def _setup_socketio(self):
        @self.socketio.on('connect')
        def handle_connect():
            logger.info(f"Client connected: {request.sid}")
            subtitle = self.subtitle_manager.get_current_subtitle()
            if subtitle:
                emit('subtitle_update', subtitle.to_dict())
                
        @self.socketio.on('disconnect')
        def handle_disconnect():
            logger.info(f"Client disconnected: {request.sid}")
            
        @self.socketio.on('request_current')
        def handle_request_current():
            subtitle = self.subtitle_manager.get_current_subtitle()
            if subtitle:
                emit('subtitle_update', subtitle.to_dict())
            else:
                emit('subtitle_update', None)
                
    def _broadcast_subtitle(self, subtitle_dict):
        if self.is_running:
            self.socketio.emit('subtitle_update', subtitle_dict)
            
    def start(self):
        if self.is_running:
            logger.warning("Web server is already running")
            return
            
        self.subtitle_manager.register_callback(self._broadcast_subtitle)
        
        self.server_thread = threading.Thread(
            target=self._run_server,
            daemon=True
        )
        self.server_thread.start()
        
        self.is_running = True
        logger.info(f"Web server started at http://{self.config.SERVER_HOST}:{self.config.SERVER_PORT}")
        
    def _run_server(self):
        try:
            self.socketio.run(
                self.app,
                host=self.config.SERVER_HOST,
                port=self.config.SERVER_PORT,
                debug=False,
                allow_unsafe_werkzeug=True
            )
        except Exception as e:
            logger.error(f"Web server error: {e}")
            
    def stop(self):
        self.is_running = False
        self.subtitle_manager.unregister_callback(self._broadcast_subtitle)
        logger.info("Web server stopped")
        
    def __enter__(self):
        self.start()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
