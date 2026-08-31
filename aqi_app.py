
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from PyQt5.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget,
                             QVBoxLayout, QFormLayout, QLineEdit, QPushButton,
                             QLabel, QMessageBox, QDialog, QComboBox, QGridLayout,
                             QHBoxLayout, QSpacerItem, QSizePolicy, QScrollArea)
from PyQt5.QtCore import Qt, QTimer, QUrl, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtNetwork import QNetworkAccessManager, QNetworkRequest
import sys
import os
import json
import requests
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas


# Function to determine AQI severity and health effects
def get_aqi_severity(aqi):
    if aqi <= 50:
        return "Good", "Minimal impact"
    elif aqi <= 100:
        return "Satisfactory", "Minor breathing discomfort to sensitive people"
    elif aqi <= 150:
        return "Moderate", "Breathing discomfort to people with lung/heart disease"
    elif aqi <= 200:
        return "Poor", "Breathing discomfort to most people on prolonged exposure"
    elif aqi <= 300:
        return "Very Poor", "Respiratory illness on prolonged exposure"
    else:
        return "Severe", "Affects healthy people, serious impact on people with diseases"

# Preprocess data function
def preprocess_data(df):
    features = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'NH3', 'O3']
    if not all(col in df.columns for col in features + ['AQI']):
        raise ValueError("Dataset missing required columns")
    X = df[features]
    y = df['AQI']
    X = X.fillna(X.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, y, X_scaled, scaler, features

# Calculate adjusted R-squared
def adjusted_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

# Train and evaluate models
def train_evaluate_models(X, y, X_scaled, features, scaler):
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    X_train_raw, X_test_raw, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        n = len(X_test)
        p = X_train.shape[1]
        adj_r2 = adjusted_r2(r2, n, p)
        
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        results[name] = {
            'model': model, 'mse': mse, 'rmse': np.sqrt(mse), 'r2': r2,
            'adjusted_r2': adj_r2, 'feature_importance': feature_importance,
            'predictions': y_pred, 'y_test': y_test
        }
    return results, X_test_raw, y_test, scaler

# Resource path function
def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

# Updated Global stylesheet with modern animations and neon aesthetic
GLOBAL_STYLESHEET = """
    QMainWindow, QDialog {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #0A0E2A, stop:1 #1A2A6C);
        font-family: 'Poppins', Arial, sans-serif;
        animation: gradientShift 10s ease infinite;
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    QLabel {
        color: #E0E7FF;
        font-size: 18px;
        text-shadow: 0 0 5px #7C3AED;
        transition: transform 0.3s ease;
    }
    QLabel:hover {
        transform: scale(1.05);
    }
    QLineEdit {
        padding: 14px;
        border: 2px solid #7C3AED;
        border-radius: 15px;
        background-color: rgba(255, 255, 255, 0.1);
        color: #E0E7FF;
        font-size: 16px;
        backdrop-filter: blur(10px);
        transition: all 0.4s ease;
    }
    QLineEdit#pollutantInput {
        background-color: rgba(255, 255, 255, 0.1);
        color: #E0E7FF;
    }
    QLineEdit#loginInput {
        padding: 14px;
        border: 2px solid #7C3AED;
        border-radius: 15px;
        background-color: rgba(255, 255, 255, 0.1);
        color: #E0E7FF;
        font-size: 26px;
    }
    QLineEdit#loginInput:hover, QLineEdit#pollutantInput:hover {
        background-color: rgba(255, 255, 255, 0.2);
        border-color: #EC4899;
        box-shadow: 0 0 15px rgba(236, 72, 153, 0.5);
        transform: translateY(-3px);
    }
    QLineEdit#loginInput:focus, QLineEdit#pollutantInput:focus {
        background-color: rgba(255, 255, 255, 0.2);
        border-color: #EC4899;
        box-shadow: 0 0 20px rgba(236, 72, 153, 0.7);
    }
    QPushButton {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #7C3AED, stop:1 #EC4899);
        color: #FFFFFF;
        padding: 14px 30px;
        border: none;
        border-radius: 15px;
        font-size: 18px;
        font-weight: bold;
        text-transform: uppercase;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4);
        transition: all 0.3s ease;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(124, 58, 237, 0.7); }
        70% { transform: scale(1.05); box-shadow: 0 0 0 10px rgba(124, 58, 237, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(124, 58, 237, 0); }
    }
    QPushButton:hover {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #EC4899, stop:1 #7C3AED);
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(236, 72, 153, 0.6);
    }
    QPushButton:pressed {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #6D28D9, stop:1 #DB2777);
        transform: translateY(2px);
        box-shadow: 0 2px 10px rgba(124, 58, 237, 0.2);
    }
    QPushButton#backButton {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #4B5563, stop:1 #6B7280);
        animation: none;
    }
    QPushButton#backButton:hover {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #6B7280, stop:1 #4B5563);
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(107, 114, 128, 0.6);
    }
    QTabWidget::pane {
        border: 3px solid #7C3AED;
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                                  stop:0 #1A2A6C, stop:1 #0A0E2A);
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }
    QTabBar::tab {
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                                  stop:0 #1A2A6C, stop:1 #0A0E2A);
        color: #E0E7FF;
        padding: 14px 30px;
        margin-right: 8px;
        border-top-left-radius: 12px;
        border-top-right-radius: 12px;
        transition: all 0.3s ease;
    }
    QTabBar::tab:selected {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #7C3AED, stop:1 #EC4899);
        color: #FFFFFF;
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.5);
    }
    QTabBar::tab:hover {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #EC4899, stop:1 #7C3AED);
        transform: translateY(-3px);
    }
    QComboBox {
        padding: 12px;
        border: 2px solid #7C3AED;
        border-radius: 15px;
        background-color: rgba(255, 255, 255, 0.1);
        color: #E0E7FF;
        font-size: 16px;
        backdrop-filter: blur(10px);
        transition: all 0.4s ease;
    }
    QComboBox#locationSelector {
        padding: 8px;
        font-size: 14px;
        max-width: 220px;
    }
    QComboBox:hover {
        background-color: rgba(255, 255, 255, 0.2);
        border-color: #EC4899;
        box-shadow: 0 0 15px rgba(236, 72, 153, 0.5);
    }
    QComboBox::drop-down {
        border: none;
        width: 30px;
    }
    QComboBox QAbstractItemView {
        background-color: #1A2A6C;
        color: #E0E7FF;
        selection-background-color: #7C3AED;
        selection-color: #FFFFFF;
        border-radius: 10px;
    }
    QWidget#resultWidget {
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                  stop:0 #1A2A6C, stop:1 #0A0E2A);
        border-radius: 15px;
        padding: 25px;
        border: 3px solid #7C3AED;
        backdrop-filter: blur(10px);
        animation: fadeIn 1s ease-in;
    }
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    QLabel#collegeLabel {
        font-family: "Times New Roman", Times, serif;
        font-size: 64px !important;
        color: #E0E7FF;
        text-shadow: 0 0 10px #EC4899;
        animation: neonGlow 2s ease-in-out infinite alternate;
    }
    @keyframes neonGlow {
        from { text-shadow: 0 0 10px #EC4899, 0 0 20px #EC4899, 0 0 30px #7C3AED; }
        to { text-shadow: 0 0 20px #EC4899, 0 0 30px #7C3AED, 0 0 40px #7C3AED; }
    }
    QLabel#resultLabel {
        font-size: 26px;
        color: #E0E7FF;
        text-shadow: 0 0 5px #7C3AED;
        animation: slideIn 0.8s ease-out;
    }
    @keyframes slideIn {
        0% { opacity: 0; transform: translateX(-20px); }
        100% { opacity: 1; transform: translateX(0); }
    }
"""

# LoginDialog class with entrance animations
class LoginDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('AQI Prediction Login')
        screen = QApplication.desktop().screenGeometry()
        width = int(screen.width() * 0.6)
        height = int(screen.height() * 0.6)
        x = (screen.width() - width) // 2
        y = (screen.height() - height) // 2
        self.setGeometry(x, y, width, height)
        
        main_layout = QVBoxLayout()
        main_layout.setSpacing(20)
        
        title_label = QLabel("<h1 style='color: #E0E7FF; font-size: 50px; text-align: center; font-family: \"Times New Roman\", Times, serif;'>Air Quality Prediction</h1>")
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        self.animate_widget(title_label, 1000)
        
        top_layout = QHBoxLayout()
        top_layout.setSpacing(30)
        
        logo1_label = QLabel(self)
        pixmap1 = QPixmap(resource_path("logo1.png")).scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        logo1_label.setPixmap(pixmap1) if not pixmap1.isNull() else logo1_label.setText("Logo 1 Missing")
        logo1_label.setAlignment(Qt.AlignLeft)
        top_layout.addWidget(logo1_label)
        self.animate_widget(logo1_label, 1200)
        
        college_label = QLabel(
            "<h2 style='font-family: \"Times New Roman\", Times, serif;'>Gayatri Vidya Parishad</h2>"
            "<p style='color: #A5B4FC; font-size: 32px; font-family: \"Times New Roman\", Times, serif;'>College for Degree and P.G. Courses (A)</p>"
            "<p style='color: #EC4899; font-size: 18px; font-family: \"Times New Roman\", Times, serif;'>(Affiliated to Andhra University [Reaccredited by NAAC] ISO 9001:2015)</p>"
        )
        college_label.setObjectName("collegeLabel")
        college_label.setAlignment(Qt.AlignCenter)
        top_layout.addWidget(college_label, 1)
        self.animate_widget(college_label, 1400)
        
        logo2_label = QLabel(self)
        pixmap2 = QPixmap(resource_path("logo2.png")).scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        logo2_label.setPixmap(pixmap2) if not pixmap2.isNull() else logo2_label.setText("Logo 2 Missing")
        logo2_label.setAlignment(Qt.AlignRight)
        top_layout.addWidget(logo2_label)
        self.animate_widget(logo2_label, 1200)
        
        main_layout.addLayout(top_layout)
        
        middle_layout = QHBoxLayout()
        middle_layout.setSpacing(20)
        
        guide_widget = QWidget()
        guide_widget.setStyleSheet("background-color: rgba(26, 42, 108, 0.8); border-radius: 15px; padding: 20px; backdrop-filter: blur(10px);")
        guide_layout = QVBoxLayout(guide_widget)
        guide_label = QLabel(
            "<h3 style='color: #E0E7FF; font-size: 28px; font-family: \"Times New Roman\", Times, serif;'>Project Guide</h3>"
            "<p style='color: #E0E7FF; font-size: 30px; font-family: \"Times New Roman\", Times, serif;'>Dr. P. Srinivasa Rao</p>"
            "<p style='color: #A5B4FC; font-size: 24px; font-family: \"Times New Roman\", Times, serif;'>Department of Computer Sciences</p>"
        )
        guide_layout.addWidget(guide_label)
        middle_layout.addWidget(guide_widget, 1)
        self.animate_widget(guide_widget, 1600)
        
        team_widget = QWidget()
        team_widget.setStyleSheet("background-color: rgba(26, 42, 108, 0.8); border-radius: 15px; padding: 20px; backdrop-filter: blur(10px);")
        team_layout = QVBoxLayout(team_widget)
        team_label = QLabel(
            "<h3 style='color: #E0E7FF; font-size: 30px; font-family: \"Times New Roman\", Times, serif;'><b>Team 8</b></h3>"
            "<p style='color: #E0E7FF; font-size: 24px; font-family: \"Times New Roman\", Times, serif;'>Project Members:</p>"
            "<p style='color: #E0E7FF; font-size: 22px; font-family: \"Times New Roman\", Times, serif;'><b>1. B. Dileep (2022-2322003)</b></p>"
            "<p style='color: #E0E7FF; font-size: 22px; font-family: \"Times New Roman\", Times, serif;'><b>2. M. Chandra Sekhar (2022-23220034)</b></p>"
            "<p style='color: #E0E7FF; font-size: 22px; font-family: \"Times New Roman\", Times, serif;'><b>3. P. Tanmaya (2022-23220035)</b></p>"
            "<p style='color: #E0E7FF; font-size: 22px; font-family: \"Times New Roman\", Times, serif;'><b>4. G. Kavya Dora (2022-23220051)</b></p>"
            "<p style='color: #A5B4FC; font-size: 30px; font-family: \"Times New Roman\", Times, serif;'>BCA-DS VI SEM</p>"
        )
        team_layout.addWidget(team_label)
        middle_layout.addWidget(team_widget, 1)
        self.animate_widget(team_widget, 1600)
        
        main_layout.addLayout(middle_layout)
        
        form_widget = QWidget()
        form_widget.setStyleSheet("background-color: rgba(26, 42, 108, 0.9); border-radius: 15px; padding: 25px; backdrop-filter: blur(10px);")
        form_layout = QFormLayout()
        form_layout.setSpacing(15)
        
        self.username = QLineEdit()
        self.username.setPlaceholderText("Enter username")
        self.username.setObjectName("loginInput")
        self.password = QLineEdit()
        self.password.setPlaceholderText("Enter password")
        self.password.setEchoMode(QLineEdit.Password)
        self.password.setObjectName("loginInput")
        
        login_button = QPushButton('Login')
        login_button.clicked.connect(self.check_login)
        
        form_layout.addRow('Username:', self.username)
        form_layout.addRow('Password:', self.password)
        form_layout.addRow('', login_button)
        
        form_widget.setLayout(form_layout)
        main_layout.addWidget(form_widget)
        self.animate_widget(form_widget, 1800)
        main_layout.addStretch()
        
        self.setLayout(main_layout)
        self.setStyleSheet(GLOBAL_STYLESHEET + """
            * {
                font-family: "Times New Roman", Times, serif;
            }
        """)
    
    def animate_widget(self, widget, duration):
        anim = QPropertyAnimation(widget, b"geometry")
        anim.setDuration(duration)
        start_geo = widget.geometry()
        anim.setStartValue(start_geo.adjusted(0, 50, 0, 50))
        anim.setEndValue(start_geo)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start()

    def check_login(self):
        if self.username.text() == "admin" and self.password.text() == "password123":
            self.accept()
        else:
            QMessageBox.critical(self, "Login Failed", "Invalid username or password", QMessageBox.Ok)

# LocationDialog class with animations
class LocationDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Select Location')
        self.setFixedSize(600, 400)
        
        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        header = QLabel("<h2 style='color: #E0E7FF;'>Enter Location Details</h2>")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        self.animate_widget(header, 1000)
        
        form_layout = QFormLayout()
        form_layout.setSpacing(10)
        
        self.state = QComboBox()
        states = [
            "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
            "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
            "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
            "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
            "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
            "Uttar Pradesh", "Uttarakhand", "West Bengal"
        ]
        self.state.addItems(states)
        self.state.setCurrentText("Andhra Pradesh")
        
        self.location = QComboBox()
        districts = [
            "Alluri Sitharama Raju", "Anakapalli", "Ananthapuramu", "Annamayya",
            "Bapatla", "Chittoor", "Dr. B.R. Ambedkar Konaseema", "East Godavari",
            "Eluru", "Guntur", "Kakinada", "Krishna", "Kurnool", "Nandyal",
            "Ntr", "Palnadu", "Parvathipuram Manyam", "Prakasam",
            "Sri Balaji", "Sri Potti Sriramulu Nellore", "Sri Sathya Sai",
            "Srikakulam", "Tirupati", "Visakhapatnam", "Vizianagaram",
            "West Godavari"
        ]
        self.location.addItems(districts)
        
        self.area = QLineEdit()
        self.area.setPlaceholderText("e.g., Rushikonda")
        self.area.setStyleSheet("color: #E0E7FF; font-size: 18px;")
        
        form_layout.addRow('State:', self.state)
        form_layout.addRow('Location:', self.location)
        form_layout.addRow('Area:', self.area)
        
        layout.addLayout(form_layout)
        
        button_layout = QHBoxLayout()
        submit_button = QPushButton('Submit')
        submit_button.clicked.connect(self.accept)
        cancel_button = QPushButton('Cancel')
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)
        button_layout.addWidget(submit_button)
        
        layout.addLayout(button_layout)
        layout.addStretch()
        
        self.setLayout(layout)
        self.setStyleSheet(GLOBAL_STYLESHEET + """
            QPushButton#cancelButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                          stop:0 #4B5563, stop:1 #6B7280);
                animation: none;
            }
            QPushButton#cancelButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, 
                                          stop:0 #6B7280, stop:1 #4B5563);
                transform: translateY(-5px);
                box-shadow: 0 6px 20px rgba(107, 114, 128, 0.6);
            }
        """)
        cancel_button.setObjectName("cancelButton")
        self.animate_widget(submit_button, 1200)
        self.animate_widget(cancel_button, 1200)

    def animate_widget(self, widget, duration):
        anim = QPropertyAnimation(widget, b"geometry")
        anim.setDuration(duration)
        start_geo = widget.geometry()
        anim.setStartValue(start_geo.adjusted(0, 50, 0, 50))
        anim.setEndValue(start_geo)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start()

# AQIApp class with enhanced animations
class AQIApp(QMainWindow):
    def __init__(self, results, scaler, features, X_test_raw, y_test, locations=None):
        super().__init__()
        self.results = results
        self.scaler = scaler
        self.features = features
        self.X_test_raw = X_test_raw
        self.y_test = y_test
        self.api_key = "33619439958263707f7abd6a09afc3aa"
        self.current_location = "Visakhapatnam"
        self.current_coords = None
        self.locations = locations if locations is not None else pd.Series(['Visakhapatnam'] * len(y_test), index=y_test.index)
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('AQI Prediction Dashboard')
        self.setGeometry(100, 100, 1200, 800)
        self.showMaximized()
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        button_layout = QHBoxLayout()
        back_button = QPushButton('Back to Login')
        back_button.setObjectName("backButton")
        back_button.clicked.connect(self.back_to_login)
        button_layout.addWidget(back_button)
        button_layout.addStretch()
        layout.addLayout(button_layout)
        self.animate_widget(back_button, 1000)
        
        header = QLabel("<h1 style='color: #E0E7FF; text-align: center; text-shadow: 0 0 10px #EC4899, 0 0 20px #7C3AED;'>AQI Prediction Dashboard</h1>")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        self.animate_widget(header, 1200)
        
        tabs = QTabWidget()
        tabs.setTabPosition(QTabWidget.North)
        layout.addWidget(tabs)
        self.animate_widget(tabs, 1400)
        
        predict_tab = QWidget()
        predict_scroll = QScrollArea()
        predict_scroll.setWidget(predict_tab)
        predict_scroll.setWidgetResizable(True)
        predict_scroll.setStyleSheet("background: transparent; border: none;")
        
        predict_layout = QVBoxLayout(predict_tab)
        predict_layout.setSpacing(20)
        
        form_widget = QWidget()
        form_widget.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1A2A6C, stop:1 #0A0E2A); border-radius: 15px; padding: 25px; border: 3px solid #7C3AED; backdrop-filter: blur(10px);")
        form_layout = QGridLayout()
        form_layout.setSpacing(15)
        
        recommended_ranges = {
            'PM2.5': '(0-12 µg/m³)', 'PM10': '(0-50 µg/m³)', 'SO2': '(0-40 µg/m³)',
            'NO2': '(0-40 µg/m³)', 'CO': '(0-2 mg/m³)', 'NH3': '(0-100 µg/m³)', 'O3': '(0-100 µg/m³)'
        }
        self.inputs = {}
        input_style = """
            QLineEdit {
                padding: 14px;
                border: 2px solid #7C3AED;
                border-radius: 15px;
                background-color: rgba(255, 255, 255, 0.1);
                color: #E0E7FF;
                font-size: 16px;
                backdrop-filter: blur(10px);
                transition: all 0.4s ease;
            }
            QLineEdit:hover {
                background-color: rgba(255, 255, 255, 0.2);
                border-color: #EC4899;
                box-shadow: 0 0 15px rgba(236, 72, 153, 0.5);
                transform: translateY(-3px);
            }
            QLineEdit:focus {
                background-color: rgba(255, 255, 255, 0.2);
                border-color: #EC4899;
                box-shadow: 0 0 20px rgba(236, 72, 153, 0.7);
            }
        """
        for i, feature in enumerate(self.features):
            label = QLabel(f"{feature} {recommended_ranges[feature]}:")
            label.setStyleSheet("color: #E0E7FF; font-size: 16px; text-shadow: 0 0 5px #7C3AED;")
            self.inputs[feature] = QLineEdit()
            self.inputs[feature].setPlaceholderText(f'Enter {feature} level')
            self.inputs[feature].setObjectName("pollutantInput")
            self.inputs[feature].setStyleSheet(input_style)
            form_layout.addWidget(label, i, 0)
            form_layout.addWidget(self.inputs[feature], i, 1)
            self.animate_widget(label, 1600 + i * 200)
            self.animate_widget(self.inputs[feature], 1600 + i * 200)
        
        fetch_button = QPushButton('Fetch Live Data')
        fetch_button.clicked.connect(self.fetch_real_time_data)
        form_layout.addWidget(fetch_button, len(self.features), 0, 1, 2, Qt.AlignCenter)
        self.animate_widget(fetch_button, 1800)
        
        button_layout = QHBoxLayout()
        predict_button = QPushButton('Predict AQI')
        predict_button.clicked.connect(self.predict_aqi)
        button_layout.addWidget(predict_button)
        
        clear_button = QPushButton('Clear')
        clear_button.clicked.connect(self.clear_inputs)
        button_layout.addWidget(clear_button)
        
        form_layout.addLayout(button_layout, len(self.features) + 1, 0, 1, 2, Qt.AlignCenter)
        self.animate_widget(predict_button, 1800)
        self.animate_widget(clear_button, 1800)
        
        form_widget.setLayout(form_layout)
        form_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        predict_layout.addWidget(form_widget, alignment=Qt.AlignCenter)
        
        results_widget = QWidget()
        results_widget.setObjectName("resultWidget")
        results_layout = QVBoxLayout(results_widget)
        
        live_aqi_widget = QWidget()
        live_aqi_widget.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1A2A6C, stop:1 #0A0E2A); border-radius: 15px; padding: 15px; border: 3px solid #7C3AED; backdrop-filter: blur(10px);")
        live_aqi_layout = QFormLayout()
        live_aqi_layout.setSpacing(12)
        self.live_aqi_label = QLabel('Live AQI: -')
        self.live_aqi_label.setObjectName("resultLabel")
        live_aqi_layout.addRow('Live AQI:', self.live_aqi_label)
        live_aqi_widget.setLayout(live_aqi_layout)
        results_layout.addWidget(live_aqi_widget)
        self.animate_widget(live_aqi_widget, 2000)
        
        self.result_labels = {}
        for model_name in self.results.keys():
            model_widget = QWidget()
            model_layout = QFormLayout()
            model_layout.setSpacing(12)
            
            self.result_labels[model_name] = {
                'AQI': QLabel('Predicted AQI: -'),
                'Severity': QLabel('Severity: -'),
                'Health': QLabel('Health Effect: -'),
                'Animation': QLabel()
            }
            
            for key, label in self.result_labels[model_name].items():
                if key != 'Animation':
                    label.setObjectName("resultLabel")
            
            model_layout.addRow(QLabel(f"<h3 style='color: #E0E7FF; text-shadow: 0 0 5px #EC4899;'>{model_name} Results</h3>"))
            model_layout.addRow('Predicted AQI:', self.result_labels[model_name]['AQI'])
            model_layout.addRow('Severity:', self.result_labels[model_name]['Severity'])
            model_layout.addRow('Health Effect:', self.result_labels[model_name]['Health'])
            
            model_widget.setLayout(model_layout)
            results_layout.addWidget(model_widget)
            self.animate_widget(model_widget, 2200)
        
        results_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        predict_layout.addWidget(results_widget)
        predict_layout.addStretch()
        
        tabs.addTab(predict_scroll, 'Predict')
        
        explore_scroll = QScrollArea()
        explore_scroll.setWidgetResizable(True)
        explore_scroll.setStyleSheet("background: transparent; border: none;")
        
        explore_container = QWidget()
        explore_layout = QVBoxLayout(explore_container)
        explore_layout.setContentsMargins(10, 10, 10, 10)
        explore_layout.setSpacing(20)
        
        self.figure = plt.figure(figsize=(12, 8), facecolor='#0A0E2A')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        ax1 = self.figure.add_subplot(221, facecolor='#1A2A6C')
        for name, result in self.results.items():
            ax1.scatter(result['y_test'], result['predictions'], label=name, alpha=0.6, s=100, edgecolor='#E0E7FF')
        ax1.plot([min(self.y_test), max(self.y_test)], [min(self.y_test), max(self.y_test)], 'r--', linewidth=2)
        ax1.set_xlabel('Actual AQI', color='#E0E7FF', fontsize=12)
        ax1.set_ylabel('Predicted AQI', color='#E0E7FF', fontsize=12)
        ax1.set_title('Predicted vs Actual AQI', color='#E0E7FF', fontsize=14)
        ax1.legend(facecolor='#1A2A6C', edgecolor='#7C3AED', labelcolor='#E0E7FF', fontsize=10)
        ax1.grid(True, color='#7C3AED', linestyle='--', alpha=0.7)
        ax1.tick_params(colors='#E0E7FF', labelsize=10)
        
        ax2 = self.figure.add_subplot(222, facecolor='#1A2A6C')
        self.X_test_raw.boxplot(column=self.features, ax=ax2, patch_artist=True, boxprops=dict(facecolor='#EC4899'))
        ax2.set_title('Pollutant Distributions', color='#E0E7FF', fontsize=14)
        ax2.set_xticklabels(self.features, rotation=45, color='#E0E7FF', fontsize=10)
        ax2.grid(True, color='#7C3AED', linestyle='--', alpha=0.7)
        ax2.tick_params(colors='#E0E7FF', labelsize=10)
        
        self.aqi_ax = self.figure.add_subplot(223, facecolor='#1A2A6C')
        
        ax4 = self.figure.add_subplot(224, facecolor='#1A2A6C')
        corr = self.X_test_raw.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax4, fmt='.2f', annot_kws={"size": 8, "color": "#E0E7FF"})
        ax4.set_title('Feature Correlations', color='#E0E7FF', fontsize=14)
        ax4.tick_params(colors='#E0E7FF', labelsize=10)
        
        self.figure.tight_layout(pad=3.0)
        
        aqi_widget = QWidget()
        aqi_layout = QVBoxLayout(aqi_widget)
        aqi_layout.setSpacing(10)
        
        self.location_selector = QComboBox()
        self.location_selector.addItems(['All Locations', 'Visakhapatnam', 'Vizianagaram', 'Srikakulam', 'Anakapalli'])
        self.location_selector.setObjectName("locationSelector")
        self.location_selector.currentIndexChanged.connect(self.update_aqi_plot)
        aqi_layout.addWidget(self.location_selector, alignment=Qt.AlignCenter)
        self.animate_widget(self.location_selector, 2400)
        
        aqi_layout.addWidget(self.canvas)
        self.animate_widget(self.canvas, 2600)
        
        self.update_aqi_plot()
        
        explore_layout.addWidget(aqi_widget)
        explore_layout.addStretch()
        
        explore_container.setLayout(explore_layout)
        explore_scroll.setWidget(explore_container)
        tabs.addTab(explore_scroll, 'Visualizations')
        
        feature_tab = QWidget()
        feature_layout = QVBoxLayout(feature_tab)
        feature_layout.setSpacing(20)
        feature_layout.setContentsMargins(10, 10, 10, 10)
        
        select_widget = QWidget()
        select_widget.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1A2A6C, stop:1 #0A0E2A); border-radius: 15px; padding: 20px; border: 3px solid #7C3AED; backdrop-filter: blur(10px);")
        select_layout = QFormLayout()
        select_layout.setSpacing(15)
        
        self.x_feature = QComboBox()
        self.y_feature = QComboBox()
        self.x_feature.addItems(self.features)
        self.y_feature.addItems(self.features + ['AQI'])
        self.x_feature.currentIndexChanged.connect(self.update_feature_plot)
        self.y_feature.currentIndexChanged.connect(self.update_feature_plot)
        
        select_layout.addRow('X-Axis Feature:', self.x_feature)
        select_layout.addRow('Y-Axis:', self.y_feature)
        
        select_widget.setLayout(select_layout)
        select_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        feature_layout.addWidget(select_widget, alignment=Qt.AlignCenter)
        self.animate_widget(select_widget, 2800)
        
        self.feature_figure = plt.figure(figsize=(8, 6), facecolor='#0A0E2A')
        self.feature_ax = self.feature_figure.add_subplot(111, facecolor='#1A2A6C')
        self.feature_canvas = FigureCanvas(self.feature_figure)
        self.feature_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        feature_layout.addWidget(self.feature_canvas)
        self.animate_widget(self.feature_canvas, 3000)
        
        self.update_feature_plot()
        feature_tab.setLayout(feature_layout)
        tabs.addTab(feature_tab, 'Feature Analysis')
        
        self.setStyleSheet(GLOBAL_STYLESHEET)

    def animate_widget(self, widget, duration):
        anim = QPropertyAnimation(widget, b"geometry")
        anim.setDuration(duration)
        start_geo = widget.geometry()
        anim.setStartValue(start_geo.adjusted(0, 50, 0, 50))
        anim.setEndValue(start_geo)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start()

    def update_aqi_plot(self):
        self.aqi_ax.clear()
        selected_location = self.location_selector.currentText()
        if selected_location == 'All Locations':
            data = self.y_test
            title = 'AQI Distribution (All Locations)'
        else:
            data = self.y_test[self.locations == selected_location]
            title = f'AQI Distribution ({selected_location})'
        self.aqi_ax.hist(data, bins=20, edgecolor='#E0E7FF', color='#7C3AED')
        self.aqi_ax.set_xlabel('AQI', color='#E0E7FF', fontsize=12)
        self.aqi_ax.set_ylabel('Frequency', color='#E0E7FF', fontsize=12)
        self.aqi_ax.set_title(title, color='#E0E7FF', fontsize=14)
        self.aqi_ax.grid(True, color='#7C3AED', linestyle='--', alpha=0.7)
        self.aqi_ax.tick_params(colors='#E0E7FF', labelsize=10)
        self.canvas.draw()

    def back_to_login(self):
        self.close()
        self.login_dialog = LoginDialog()
        if self.login_dialog.exec_() == QDialog.Accepted:
            location = LocationDialog()
            if location.exec_() == QDialog.Accepted:
                self.current_location = location.location.currentText() if location.location.currentText() else "Visakhapatnam"
            self.show()

    def get_coordinates(self, location):
        district_coords = {
            "Alluri Sitharama Raju": (18.1167, 82.6667),
            "Anakapalli": (17.6868, 83.0088),
            "Ananthapuramu": (14.6819, 77.6006),
            "Annamayya": (14.1667, 78.8333),
            "Bapatla": (15.9042, 80.4676),
            "Chittoor": (13.2172, 79.1003),
            "Dr. B.R. Ambedkar Konaseema": (16.5833, 82.1667),
            "East Godavari": (17.0000, 82.0000),
            "Eluru": (16.7107, 81.0952),
            "Guntur": (16.3067, 80.4365),
            "Kakinada": (16.9891, 82.2475),
            "Krishna": (16.6090, 81.1037),
            "Kurnool": (15.8281, 78.0373),
            "Nandyal": (15.4786, 78.4836),
            "Ntr": (16.6000, 80.6000),
            "Palnadu": (16.4333, 80.1000),
            "Parvathipuram Manyam": (18.7833, 83.4333),
            "Prakasam": (15.3485, 79.5603),
            "Sri Balaji": (13.8333, 79.6667),
            "Sri Potti Sriramulu Nellore": (14.4426, 79.9865),
            "Sri Sathya Sai": (14.1667, 77.8333),
            "Srikakulam": (18.2969, 83.8964),
            "Tirupati": (13.6355, 79.4199),
            "Visakhapatnam": (17.6868, 83.2185),
            "Vizianagaram": (18.1067, 83.3956),
            "West Godavari": (16.9177, 81.3399)
        }
        return district_coords.get(location, (17.6868, 83.2185))

    def fetch_real_time_data(self):
        coords = self.get_coordinates(self.current_location)
        if not coords:
            QMessageBox.critical(self, "Location Error", f"Could not find coordinates for {self.current_location}", QMessageBox.Ok)
            return
        
        lat, lon = coords
        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={self.api_key}"
        
        try:
            response = requests.get(url)
            if response.status_code != 200:
                raise Exception(f"API request failed with status {response.status_code}: {response.text}")
            
            data = response.json()
            components = data['list'][0]['components']
            
            pollutant_mapping = {
                'pm2_5': ('PM2.5', 1),
                'pm10': ('PM10', 1),
                'so2': ('SO2', 1),
                'no2': ('NO2', 1),
                'co': ('CO', 0.001),
                'nh3': ('NH3', 1),
                'o3': ('O3', 1)
            }
            
            for api_key, (feature, scale) in pollutant_mapping.items():
                value = components.get(api_key, 0) * scale
                self.inputs[feature].setText(f"{value:.2f}")
            
            live_aqi = data['list'][0]['main']['aqi'] * 50
            self.live_aqi_label.setText(f'Live AQI: <span style="color: #FFD700">{live_aqi:.1f}</span>')
                
        except Exception as e:
            QMessageBox.critical(self, "API Error", f"Failed to fetch live data: {str(e)}", QMessageBox.Ok)

    def clear_inputs(self):
        for feature in self.features:
            self.inputs[feature].clear()

    def update_feature_plot(self):
        self.feature_ax.clear()
        x_col = self.x_feature.currentText()
        y_col = self.y_feature.currentText()
        if y_col == 'AQI':
            y_data = self.y_test
        else:
            y_data = self.X_test_raw[y_col]
        self.feature_ax.scatter(self.X_test_raw[x_col], y_data, alpha=0.6, s=100, color='#EC4899', edgecolor='#E0E7FF')
        self.feature_ax.set_xlabel(x_col, color='#E0E7FF', fontsize=14)
        self.feature_ax.set_ylabel(y_col, color='#E0E7FF', fontsize=14)
        self.feature_ax.set_title(f'{x_col} vs {y_col}', color='#E0E7FF', fontsize=16, pad=15)
        self.feature_ax.grid(True, color='#7C3AED', linestyle='--', alpha=0.7)
        self.feature_ax.tick_params(colors='#E0E7FF', labelsize=12)
        self.feature_figure.tight_layout()
        self.feature_canvas.draw()
    
    def predict_aqi(self):
        try:
            user_input = {}
            for feature in self.features:
                value = self.inputs[feature].text()
                if not value:
                    raise ValueError(f"Please enter a value for {feature}")
                value = float(value)
                if value < 0:
                    raise ValueError(f"{feature} cannot be negative")
                user_input[feature] = value
            
            user_df = pd.DataFrame([user_input], columns=self.features)
            user_scaled = self.scaler.transform(user_df)
            
            for name, result in self.results.items():
                pred = result['model'].predict(user_scaled)[0]
                severity, health_effect = get_aqi_severity(pred)
                self.result_labels[name]['AQI'].setText(f'Predicted AQI: <span style="color: #EC4899">{pred:.1f}</span>')
                self.result_labels[name]['Severity'].setText(f'Severity: <span style="color: #7C3AED">{severity}</span>')
                self.result_labels[name]['Health'].setText(f'Health Effect: <span style="color: #E0E7FF">{health_effect}</span>')
                self.animate_widget(self.result_labels[name]['AQI'], 800)
                self.animate_widget(self.result_labels[name]['Severity'], 800)
                self.animate_widget(self.result_labels[name]['Health'], 800)
                
        except ValueError as e:
            QMessageBox.critical(self, "Input Error", str(e), QMessageBox.Ok)

def main():
    file_path = resource_path('Grok.csv')
    if not os.path.exists(file_path):
        print(f"Error: Dataset not found at {file_path}")
        return
    
    df = pd.read_csv(file_path)
    
    try:
        X, y, X_scaled, scaler, features = preprocess_data(df)
    except ValueError as e:
        print(f"Error: {e}")
        return
    
    results, X_test_raw, y_test, scaler = train_evaluate_models(X, y, X_scaled, features, scaler)
    
    locations = pd.Series(
        np.random.choice(["Visakhapatnam", "Vizianagaram", "Anakapalli", "Srikakulam"], size=len(y_test)),
        index=y_test.index
    )
    
    app = QApplication(sys.argv)
    
    login = LoginDialog()
    if login.exec_() != QDialog.Accepted:
        return
    
    location = LocationDialog()
    if location.exec_() == QDialog.Accepted:
        location_info = {
            'state': location.state.currentText(),
            'location': location.location.currentText(),
            'area': location.area.text()
        }
        print(f"Location Info: {location_info}")
    
    window = AQIApp(results, scaler, features, X_test_raw, y_test, locations)
    window.current_location = location.location.currentText() if location.location.currentText() else "Visakhapatnam"
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
