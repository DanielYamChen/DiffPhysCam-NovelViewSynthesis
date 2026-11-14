set -x
python calc_metrics.py --scene SimScene01 --cond full
python calc_metrics.py --scene SimScene01 --cond wo_defocus
python calc_metrics.py --scene SimScene01 --cond wo_expsr
python calc_metrics.py --scene SimScene01 --cond wo_camera

python calc_metrics.py --scene SimScene02 --cond full
python calc_metrics.py --scene SimScene02 --cond wo_defocus
python calc_metrics.py --scene SimScene02 --cond wo_expsr
python calc_metrics.py --scene SimScene02 --cond wo_camera

python calc_metrics.py --scene SimScene03 --cond full
python calc_metrics.py --scene SimScene03 --cond wo_defocus
python calc_metrics.py --scene SimScene03 --cond wo_expsr
python calc_metrics.py --scene SimScene03 --cond wo_camera

python calc_metrics.py --scene RealScene01 --cond full --defocus_type gaussian
python calc_metrics.py --scene RealScene01 --cond full --defocus_type uniform
python calc_metrics.py --scene RealScene01 --cond wo_defocus
python calc_metrics.py --scene RealScene01 --cond wo_expsr --defocus_type gaussian
python calc_metrics.py --scene RealScene01 --cond wo_expsr --defocus_type uniform
python calc_metrics.py --scene RealScene01 --cond wo_camera

python calc_metrics.py --scene RealScene02 --cond full --defocus_type gaussian
python calc_metrics.py --scene RealScene02 --cond full --defocus_type uniform
python calc_metrics.py --scene RealScene02 --cond wo_defocus
python calc_metrics.py --scene RealScene02 --cond wo_expsr --defocus_type gaussian
python calc_metrics.py --scene RealScene02 --cond wo_expsr --defocus_type uniform
python calc_metrics.py --scene RealScene02 --cond wo_camera
