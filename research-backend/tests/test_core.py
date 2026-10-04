import io
import unittest
from PIL import Image
from imaging import load_image, preprocess, statistics
from pipeline import validate_boxes, run_pipeline

class CoreTests(unittest.TestCase):
    def test_image_roundtrip_and_aspect_ratio(self):
        buf = io.BytesIO(); Image.new('L', (100, 50), 100).save(buf, 'PNG')
        image = load_image(buf.getvalue())
        prepared = preprocess(image, 640)
        self.assertEqual(prepared.size, (640,640))
        self.assertEqual(prepared.getpixel((320,320)), 100)
        self.assertEqual(prepared.getpixel((320,0)), 0)
        self.assertEqual(statistics(image)['mean_intensity'], 100)

    def test_invalid_input(self):
        with self.assertRaises(ValueError): load_image(b'not an image')
        with self.assertRaises(ValueError): load_image(b'')

    def test_predictions_require_weights(self):
        with self.assertRaises(ValueError): run_pipeline(Image.new('L',(640,640)), '/nonexistent')

    def test_detection_contract(self):
        self.assertEqual(validate_boxes([],640,['opacity'],.5), [])
        self.assertEqual(len(validate_boxes([[0,0,20,30,.8,0]],640,['opacity'],.5)),1)
        for rows in [[[0,0,20,30,float('nan'),0]], [[0,0,20,30,.8,1]], [[0,0,700,30,.8,0]]]:
            with self.assertRaises(ValueError): validate_boxes(rows,640,['opacity'],.5)

if __name__ == '__main__': unittest.main()
