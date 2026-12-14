import unittest, numpy as np, cv2, math
from backend.p_eye_geo_cal_v0 import CalConfig, board_object_points, calibrate_board

class TestGeoCalV02(unittest.TestCase):
    def test_board_calibration_recovers_focal_on_synthetic(self):
        cfg=CalConfig(); obj=board_object_points(1.815,1.060,0.600,0.454,0.150)
        f=720.0; w,h=852,480; K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1]],float)
        rv=np.array([0.12,-0.45,0.04],float); tv=np.array([0.3,-0.2,7.0],float)
        img,_=cv2.projectPoints(obj,rv,tv,K,None); img=img[:,0,:]
        out=calibrate_board(img,w,h,obj,cfg)
        self.assertEqual(out['status'],'AVAILABLE')
        self.assertLess(abs(out['focal_length_px']-f),2.0)
        self.assertLess(out['reprojection_rmse_px'],0.05)

if __name__=='__main__': unittest.main()
