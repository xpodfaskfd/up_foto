
import os
import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from flask_socketio import SocketIO, emit, join_room
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename

import uuid
import threading
import time
import json

from PIL import Image
from datetime import datetime


# ============================================================
# ПУТИ И КОНФИГУРАЦИЯ
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
STATIC_FOLDER = os.path.join(BASE_DIR, 'static')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'enhancer_model.tflite')

INSTANCE_FOLDER = os.path.join(BASE_DIR, 'instance')
DATABASE_PATH = os.path.join(INSTANCE_FOLDER, 'tasks.db')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
os.makedirs(INSTANCE_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {
    'png',
    'jpg',
    'jpeg',
    'bmp',
    'tiff',
    'tif',
    'webp',
    'jfif'
}

app = Flask(
    __name__,
    static_folder=STATIC_FOLDER,
    static_url_path='/static'
)

app.config['SECRET_KEY'] = os.environ.get(
    'SECRET_KEY',
    'change-this-secret-key'
)

app.config['SQLALCHEMY_DATABASE_URI'] = (
    'sqlite:///' + DATABASE_PATH.replace('\\', '/')
)

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

CORS(app)

socketio = SocketIO(
    app,
    cors_allowed_origins="*"
)

db = SQLAlchemy(app)


# ============================================================
# МОДЕЛЬ ЗАДАЧИ
# ============================================================

class Task(db.Model):
    id = db.Column(db.String(64), primary_key=True)

    filename = db.Column(db.String(256))

    status = db.Column(
        db.String(32),
        default='pending'
    )

    progress = db.Column(
        db.Integer,
        default=0
    )

    result_url = db.Column(
        db.String(256),
        nullable=True
    )

    coeffs_json = db.Column(
        db.Text,
        nullable=True
    )

    error = db.Column(
        db.Text,
        nullable=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    def to_dict(self):
        coefficients = None

        if self.coeffs_json:
            try:
                coefficients = json.loads(
                    self.coeffs_json
                )
            except (TypeError, ValueError):
                coefficients = None

        original_filename = self.filename or ''

        prefix = self.id + '_'

        if original_filename.startswith(prefix):
            original_filename = original_filename[len(prefix):]

        result = {
            'id': self.id,
            'task_id': self.id,
            'filename': original_filename,
            'status': self.status,
            'progress': self.progress,
            'result_url': self.result_url,
            'output_url': self.result_url,
            'preview_url': self.result_url,
            'coefficients': coefficients,
            'error': self.error,
            'created_at': (
                self.created_at.isoformat()
                if self.created_at else None
            )
        }

        if self.status == 'done' and self.result_url:
            result_path = os.path.join(
                STATIC_FOLDER,
                os.path.basename(self.result_url)
            )

            if os.path.isfile(result_path):
                try:
                    with Image.open(result_path) as image:
                        result['result_dimensions'] = {
                            'width': image.width,
                            'height': image.height
                        }

                    result['result_size'] = os.path.getsize(
                        result_path
                    )

                except Exception:
                    pass

        return result


with app.app_context():
    db.create_all()


# ============================================================
# TFLITE-МОДЕЛЬ
# ============================================================

_interpreter = None
_input_details = None
_output_details = None

_model_lock = threading.Lock()


def get_interpreter():
    global _interpreter
    global _input_details
    global _output_details

    with _model_lock:
        if _interpreter is None:

            if not os.path.isfile(MODEL_PATH):
                raise FileNotFoundError(
                    f'TFLite model not found: {MODEL_PATH}'
                )

            print('Loading TFLite model...')

            _interpreter = tf.lite.Interpreter(
                model_path=MODEL_PATH
            )

            _interpreter.allocate_tensors()

            _input_details = (
                _interpreter.get_input_details()
            )

            _output_details = (
                _interpreter.get_output_details()
            )

            print('TFLite model loaded')

        return (
            _interpreter,
            _input_details,
            _output_details
        )


# ============================================================
# ОЧЕРЕДЬ
# ============================================================

task_queue = []

queue_lock = threading.Lock()

worker_thread = None


def allowed_file(filename):
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def emit_task_update(task):
    socketio.emit(
        'task_update',
        task.to_dict(),
        room=task.id
    )


def update_task_progress(task, progress):
    task.progress = progress

    db.session.commit()

    emit_task_update(task)


def is_task_aborted(task_id):
    task = db.session.get(
        Task,
        task_id
    )

    return (
        task is None
        or task.status == 'aborted'
    )


# ============================================================
# ЧТЕНИЕ ИЗОБРАЖЕНИЙ
# ============================================================

def read_image(filepath):
    try:
        image_data = np.fromfile(
            filepath,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_data,
            cv2.IMREAD_COLOR
        )

        if image is not None:
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

    except Exception as error:
        print(f'OpenCV read error: {error}')

    try:
        with Image.open(filepath) as image:
            return np.array(
                image.convert('RGB')
            )

    except Exception as error:
        print(f'PIL read error: {error}')

    return None


# ============================================================
# УЛУЧШЕНИЕ ИЗОБРАЖЕНИЙ
# ============================================================

def enhance_image(original_img):
    interpreter, input_details, output_details = (
        get_interpreter()
    )

    small = cv2.resize(
        original_img,
        (128, 128)
    ) / 255.0

    input_data = np.expand_dims(
        small,
        axis=0
    ).astype(np.float32)

    with _model_lock:
        interpreter.set_tensor(
            input_details[0]['index'],
            input_data
        )

        interpreter.invoke()

        coeffs = interpreter.get_tensor(
            output_details[0]['index']
        )[0]

    k_brightness = 0.5 + coeffs[0] * 1.5
    k_contrast = 0.5 + coeffs[1] * 1.5
    k_saturation = coeffs[2] * 2.0

    result = (
        original_img.astype(np.float32) / 255.0
    )

    result = (
        result * k_contrast
        + (128 / 255.0) * (1 - k_contrast)
        + (k_brightness - 1) * 0.5
    )

    result = np.clip(
        result,
        0,
        1
    )

    hsv = cv2.cvtColor(
        (result * 255).astype(np.uint8),
        cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    hsv[:, :, 1] = (
        hsv[:, :, 1] * k_saturation
    )

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1],
        0,
        255
    )

    result = cv2.cvtColor(
        hsv.astype(np.uint8),
        cv2.COLOR_HSV2RGB
    )

    return result, coeffs


# ============================================================
# ОБРАБОТКА ЗАДАЧИ
# ============================================================

def process_task(task_id):
    with app.app_context():

        print(f'Processing task {task_id}')

        task = db.session.get(
            Task,
            task_id
        )

        if not task:
            return

        if task.status == 'aborted':
            return

        try:
            task.status = 'processing'
            task.progress = 0
            task.error = None

            db.session.commit()

            emit_task_update(task)

            filepath = os.path.join(
                UPLOAD_FOLDER,
                task.filename
            )

            original = read_image(filepath)

            if original is None:
                raise ValueError(
                    'Не удалось прочитать изображение.'
                )

            if is_task_aborted(task_id):
                return

            update_task_progress(task, 30)

            enhanced, coeffs = enhance_image(
                original
            )

            if is_task_aborted(task_id):
                return

            update_task_progress(task, 80)

            result_filename = (
                f'enhanced_{uuid.uuid4().hex}.jpg'
            )

            result_path = os.path.join(
                STATIC_FOLDER,
                result_filename
            )

            success = cv2.imwrite(
                result_path,
                cv2.cvtColor(
                    enhanced,
                    cv2.COLOR_RGB2BGR
                ),
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95
                ]
            )

            if not success:
                raise IOError(
                    'Не удалось сохранить результат обработки.'
                )

            if is_task_aborted(task_id):
                if os.path.exists(result_path):
                    os.remove(result_path)
                return

            task = db.session.get(
                Task,
                task_id
            )

            if not task or task.status == 'aborted':
                if os.path.exists(result_path):
                    os.remove(result_path)
                return

            task.status = 'done'
            task.progress = 100

            task.result_url = (
                f'/static/{result_filename}'
            )

            task.coeffs_json = json.dumps({
                'brightness': round(
                    float(coeffs[0]),
                    3
                ),
                'contrast': round(
                    float(coeffs[1]),
                    3
                ),
                'saturation': round(
                    float(coeffs[2]),
                    3
                )
            })

            task.error = None

            db.session.commit()

            emit_task_update(task)

            print(f'Task {task_id} done')

            if os.path.exists(filepath):
                os.remove(filepath)

        except Exception as error:
            print(
                f'Task {task_id} error: {str(error)}'
            )

            db.session.rollback()

            task = db.session.get(
                Task,
                task_id
            )

            if task and task.status != 'aborted':
                task.status = 'error'
                task.error = str(error)

                db.session.commit()

                emit_task_update(task)

        finally:
            db.session.remove()


# ============================================================
# ВОССТАНОВЛЕНИЕ НЕЗАВЕРШЁННЫХ ЗАДАЧ
# ============================================================

def recover_tasks():
    with app.app_context():

        pending_tasks = Task.query.filter(
            Task.status.in_([
                'pending',
                'processing'
            ])
        ).all()

        with queue_lock:

            for task in pending_tasks:

                filepath = os.path.join(
                    UPLOAD_FOLDER,
                    task.filename
                )

                if os.path.isfile(filepath):

                    task.status = 'pending'
                    task.progress = 0
                    task.error = None

                    if task.id not in task_queue:
                        task_queue.append(task.id)

                else:

                    task.status = 'error'

                    task.error = (
                        'Исходный файл не найден после перезапуска сервера. '
                        'Загрузите фотографию повторно.'
                    )

            db.session.commit()

        print(
            f'Recovered {len(pending_tasks)} unfinished tasks'
        )


# ============================================================
# РАБОТНИК ОЧЕРЕДИ
# ============================================================

def queue_worker():
    print('Queue worker started')

    while True:
        task_id = None

        with queue_lock:
            if task_queue:
                task_id = task_queue.pop(0)

        if task_id:
            try:
                process_task(task_id)

            except Exception as error:
                print(
                    f'Queue worker error: {error}'
                )

        else:
            time.sleep(0.5)


def start_worker():
    global worker_thread

    if (
        worker_thread is None
        or not worker_thread.is_alive()
    ):
        worker_thread = threading.Thread(
            target=queue_worker,
            daemon=True
        )

        worker_thread.start()

        print('Worker thread started')


# Восстанавливаем очередь до запуска обработчика.
recover_tasks()
start_worker()


# ============================================================
# СТРАНИЦЫ
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


# ============================================================
# СОЗДАНИЕ ЗАДАЧИ
# ============================================================

@app.route('/task', methods=['POST'])
def create_task():

    if 'file' not in request.files:
        return jsonify({
            'error': 'Файл не передан.'
        }), 400

    file = request.files['file']

    if not file or file.filename == '':
        return jsonify({
            'error': 'Файл не выбран.'
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': 'Формат файла не поддерживается.'
        }), 400

    original_filename = secure_filename(
        file.filename
    )

    if not original_filename:
        return jsonify({
            'error': 'Некорректное имя файла.'
        }), 400

    task_id = uuid.uuid4().hex

    unique_name = (
        f'{task_id}_{original_filename}'
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        unique_name
    )

    try:
        file.save(filepath)

        with Image.open(filepath) as image:
            image.verify()

    except Exception:
        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            'error': 'Не удалось прочитать загруженное изображение.'
        }), 400

    task = Task(
        id=task_id,
        filename=unique_name,
        status='pending',
        progress=0
    )

    try:
        db.session.add(task)
        db.session.commit()

    except Exception:
        db.session.rollback()

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            'error': 'Не удалось создать задачу.'
        }), 500

    with queue_lock:
        task_queue.append(task_id)

    emit_task_update(task)

    return jsonify({
        'task_id': task_id,
        'id': task_id,
        'status': 'pending',
        'progress': 0
    }), 202


# ============================================================
# ПОЛУЧЕНИЕ ОДНОЙ ЗАДАЧИ
# ============================================================

@app.route(
    '/task/<task_id>',
    methods=['GET']
)
@app.route(
    '/task/<task_id>/status',
    methods=['GET']
)
def get_status(task_id):

    task = db.session.get(
        Task,
        task_id
    )

    if not task:
        return jsonify({
            'error': 'Задача не найдена.'
        }), 404

    return jsonify(
        task.to_dict()
    )


# ============================================================
# ПОЛУЧЕНИЕ ВСЕХ ЗАДАЧ
# ============================================================

@app.route('/tasks', methods=['GET'])
def get_tasks():

    saved_tasks = Task.query.order_by(
        Task.created_at.desc()
    ).all()

    return jsonify({
        'tasks': [
            task.to_dict()
            for task in saved_tasks
        ]
    })


# ============================================================
# ОТМЕНА ЗАДАЧИ
# ============================================================

@app.route(
    '/task/<task_id>',
    methods=['DELETE']
)
def abort_task(task_id):

    task = db.session.get(
        Task,
        task_id
    )

    if not task:
        return jsonify({
            'error': 'Задача не найдена.'
        }), 404

    if task.status in [
        'done',
        'error',
        'aborted'
    ]:
        return jsonify({
            'error': 'Задача уже завершена.'
        }), 400

    with queue_lock:
        if task_id in task_queue:
            task_queue.remove(task_id)

    task.status = 'aborted'

    db.session.commit()

    filepath = os.path.join(
        UPLOAD_FOLDER,
        task.filename
    )

    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except OSError:
            pass

    emit_task_update(task)

    return jsonify({
        'success': True,
        'status': 'aborted'
    })


# ============================================================
# СКАЧИВАНИЕ РЕЗУЛЬТАТА
# ============================================================

@app.route(
    '/task/<task_id>/result',
    methods=['GET']
)
def get_result(task_id):

    task = db.session.get(
        Task,
        task_id
    )

    if not task:
        return jsonify({
            'error': 'Задача не найдена.'
        }), 404

    if task.status != 'done':
        return jsonify({
            'error': 'Обработка ещё не завершена.'
        }), 400

    if not task.result_url:
        return jsonify({
            'error': 'Результат недоступен.'
        }), 404

    filename = os.path.basename(
        task.result_url
    )

    result_path = os.path.join(
        STATIC_FOLDER,
        filename
    )

    if not os.path.isfile(result_path):
        return jsonify({
            'error': 'Файл результата не найден.'
        }), 404

    return send_file(
        result_path,
        mimetype='image/jpeg',
        as_attachment=True,
        download_name=f'enhanced_{filename}'
    )


# ============================================================
# SOCKET.IO
# ============================================================

@socketio.on('connect')
def handle_connect():
    print('Client connected')


@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')


@socketio.on('subscribe')
def handle_subscribe(data):

    if not isinstance(data, dict):
        return

    task_id = data.get('task_id')

    if not task_id:
        return

    task = db.session.get(
        Task,
        task_id
    )

    if task:
        join_room(task_id)

        emit(
            'task_update',
            task.to_dict()
        )


# ============================================================
# ОБРАБОТКА ОШИБОК
# ============================================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        'error': 'Размер файла превышает допустимые 50 МБ.'
    }), 413


@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()

    return jsonify({
        'error': 'Внутренняя ошибка сервера.'
    }), 500


# ============================================================
# ЗАПУСК
# ============================================================

if __name__ == '__main__':

    port = int(
        os.environ.get('PORT', 5000)
    )

    socketio.run(
        app,
        debug=False,
        host='0.0.0.0',
        port=port,
        allow_unsafe_werkzeug=True
    )
