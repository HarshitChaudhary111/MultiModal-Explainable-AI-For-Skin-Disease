"""Stable label order shared by training, evaluation, and UI."""
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
DESCRIPTIONS = {
    'akiec': 'Actinic keratoses and intraepithelial carcinoma (Bowen disease)',
    'bcc': 'Basal cell carcinoma', 'bkl': 'Benign keratosis-like lesions',
    'df': 'Dermatofibroma', 'mel': 'Melanoma', 'nv': 'Melanocytic nevi',
    'vasc': 'Vascular lesions',
}
FEATURES = ['age', 'sex', 'localization']
PLAIN_DESCRIPTIONS = {
    'akiec': 'A dataset group covering precancerous sun-damaged lesions and cancers limited to the skin’s outer layer.',
    'bcc': 'A common type of skin cancer.',
    'bkl': 'A group of noncancerous keratosis-like skin growths, including some age-related spots.',
    'df': 'A benign skin lump made of fibrous tissue.',
    'mel': 'A type of skin cancer developing from pigment-producing cells.',
    'nv': 'Moles formed by a local growth of pigment-producing cells.',
    'vasc': 'A group of skin lesions involving blood vessels.',
}
CATEGORY_SOURCES = {
    'akiec': 'https://dermnetnz.org/topics/actinic-keratosis',
    'bcc': 'https://dermnetnz.org/topics/basal-cell-carcinoma',
    'bkl': 'https://dermnetnz.org/topics/seborrhoeic-keratosis',
    'df': 'https://dermnetnz.org/topics/dermatofibroma',
    'mel': 'https://dermnetnz.org/topics/melanoma',
    'nv': 'https://dermnetnz.org/topics/melanocytic-naevus',
    'vasc': 'https://dermnetnz.org/topics/vascular-proliferations-and-abnormalities-of-blood-vessels',
}
