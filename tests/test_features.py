import numpy as np
from texturelab import describe, corrupt, classifier

def test_descriptors():
    image = np.random.default_rng(42).random((64,64,3), dtype=np.float32)
    result = describe(image)
    assert set(result) == {'pixels','lbp','gabor','scattering'}
    assert all(v.ndim == 1 and np.isfinite(v).all() for v in result.values())
    assert result['pixels'].size == 256
    assert result['lbp'].size == 162

def test_corruptions():
    image = np.ones((64,64,3), dtype=np.float32)*.5
    for kind,level in [('noise',.1),('blur',1),('rotation',30),('brightness',.5),('jpeg',20)]:
        out = corrupt(image,kind,level,np.random.default_rng(42))
        assert out.shape == image.shape and 0 <= out.min() <= out.max() <= 1

def test_classifier():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30,12))
    y = np.repeat(np.arange(3),10)
    for name in ('logistic','svm','forest','xgb'):
        model = classifier(name,3,True).fit(x,y)
        assert model.predict(x).shape == y.shape
