"""The app's visual identity: one cohesive dark theme, applied once via
QApplication.setStyleSheet(). Keeping every color in one dict makes it easy
to retheme later without hunting through widget code for stray hex values.
"""

COLORS = {
    "bg": "#1c1d21",
    "panel": "#232428",
    "panel_alt": "#2a2b30",
    "border": "#37383f",
    "border_light": "#45464e",
    "text": "#e9e9ec",
    "text_dim": "#9a9ba5",
    "accent": "#5b8cff",
    "accent_hover": "#6f9bff",
    "accent_pressed": "#4a76e0",
    "accent_text": "#0d1117",
    "success": "#30a46c",
    "success_hover": "#3bb579",
    "danger": "#e5484d",
}

STYLESHEET = """
QWidget {
    background-color: %(bg)s;
    color: %(text)s;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}

QMainWindow, QDialog { background-color: %(bg)s; }

/* --- Menu bar & menus --- */
QMenuBar { background-color: %(panel)s; border-bottom: 1px solid %(border)s; padding: 2px 4px; }
QMenuBar::item { background: transparent; padding: 5px 10px; border-radius: 4px; }
QMenuBar::item:selected { background-color: %(panel_alt)s; }
QMenu { background-color: %(panel)s; border: 1px solid %(border)s; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background-color: %(accent)s; color: %(accent_text)s; }
QMenu::separator { height: 1px; background: %(border)s; margin: 4px 8px; }

/* --- Toolbar --- */
QToolBar {
    background-color: %(panel)s;
    border-bottom: 1px solid %(border)s;
    padding: 6px 10px;
    spacing: 4px;
}
QToolBar::separator { background-color: %(border)s; width: 1px; margin: 4px 8px; }

QToolButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px;
}
QToolButton:hover { background-color: %(panel_alt)s; border-color: %(border_light)s; }
QToolButton:pressed { background-color: %(border)s; }
QToolButton:checked { background-color: %(accent)s; border-color: %(accent)s; }

/* --- Buttons --- */
QPushButton {
    background-color: %(panel_alt)s;
    border: 1px solid %(border_light)s;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover { background-color: %(border)s; }
QPushButton:pressed { background-color: %(border_light)s; }
QPushButton:disabled { color: %(text_dim)s; background-color: %(panel)s; border-color: %(border)s; }

QPushButton#primaryButton {
    background-color: %(accent)s;
    color: %(accent_text)s;
    border: none;
    font-weight: 600;
    padding: 7px 18px;
}
QPushButton#primaryButton:hover { background-color: %(accent_hover)s; }
QPushButton#primaryButton:pressed { background-color: %(accent_pressed)s; }
QPushButton#primaryButton:disabled { background-color: %(panel_alt)s; color: %(text_dim)s; }

QPushButton#successButton {
    background-color: %(success)s;
    color: #ffffff;
    border: none;
    font-weight: 600;
    padding: 6px 14px;
}
QPushButton#successButton:hover { background-color: %(success_hover)s; }
QPushButton#successButton:disabled { background-color: %(panel_alt)s; color: %(text_dim)s; }

/* --- Panels & Cards --- */
QFrame#canvasFrame, QFrame#compareFrame {
    background-color: %(panel)s;
    border: 1px solid %(border)s;
    border-radius: 8px;
}
QFrame#subCard {
    background-color: %(panel_alt)s;
    border: 1px solid %(border)s;
    border-radius: 6px;
}
QLabel#panelTitle { color: %(text_dim)s; font-size: 10px; font-weight: 600; padding: 0px 2px 3px 2px; }
QLabel#brandTitle { font-size: 15px; font-weight: 600; color: %(text)s; }
QLabel#brandTag { font-size: 11px; color: %(text_dim)s; }
QLabel#coordBadge {
    color: %(text)s;
    background-color: %(panel_alt)s;
    border: 1px solid %(border)s;
    border-radius: 4px;
    padding: 3px 8px;
    font-family: "Menlo", "Consolas", monospace;
    font-size: 11px;
}
QLabel#mathReadout {
    color: %(text)s;
    background-color: %(bg)s;
    border: 1px solid %(border)s;
    border-radius: 6px;
    padding: 8px;
    font-family: "Menlo", "Consolas", monospace;
    font-size: 11.5px;
}

/* --- Tabs --- */
QTabWidget::pane {
    border: 1px solid %(border)s;
    border-radius: 6px;
    background-color: %(panel)s;
    padding: 6px;
}
QTabBar::tab {
    background-color: %(panel_alt)s;
    color: %(text_dim)s;
    border: 1px solid %(border)s;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 12px;
    margin-right: 3px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: %(accent)s;
    color: %(accent_text)s;
    border-color: %(accent)s;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: %(border)s;
    color: %(text)s;
}

/* --- GroupBox & ScrollArea --- */
QGroupBox {
    border: 1px solid %(border)s;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: %(text_dim)s;
    font-size: 11px;
}
QScrollArea { border: none; background: transparent; }

/* --- Inputs --- */
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: %(panel_alt)s;
    border: 1px solid %(border_light)s;
    border-radius: 6px;
    padding: 4px 8px;
}
QComboBox { min-width: 90px; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: %(accent)s; }
QComboBox QAbstractItemView {
    background-color: %(panel)s;
    border: 1px solid %(border)s;
    selection-background-color: %(accent)s;
    selection-color: %(accent_text)s;
    outline: none;
}

QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid %(border_light)s;
    background-color: %(panel_alt)s;
}
QCheckBox::indicator:checked {
    background-color: %(accent)s;
    border-color: %(accent)s;
}

QSlider::groove:horizontal { height: 4px; background: %(border_light)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(accent)s; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::sub-page:horizontal { background: %(accent)s; border-radius: 2px; }

/* --- Status bar --- */
QStatusBar { background-color: %(panel)s; border-top: 1px solid %(border)s; color: %(text_dim)s; }
QStatusBar::item { border: none; }
QLabel#statusBadge {
    color: %(text_dim)s;
    background-color: %(panel_alt)s;
    border-radius: 4px;
    padding: 2px 8px;
    margin: 2px 0;
}

QProgressBar {
    background-color: %(panel_alt)s;
    border: none;
    border-radius: 3px;
    max-height: 6px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk { background-color: %(accent)s; border-radius: 3px; }

/* --- Splitter --- */
QSplitter::handle { background-color: %(bg)s; width: 10px; }

/* --- Scrollbars --- */
QScrollBar:vertical { background: %(panel)s; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: %(border_light)s; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QToolTip {
    background-color: %(panel_alt)s;
    color: %(text)s;
    border: 1px solid %(border_light)s;
    padding: 4px 6px;
    border-radius: 4px;
}
""" % COLORS
