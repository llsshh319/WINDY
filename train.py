# import warnings
# warnings.filterwarnings('ignore')

from utils.utils import get_dist_info
from parser import create_parser
from exp import BaseExperiment


if __name__ == '__main__':
    args = create_parser().parse_args()
    import time
    # Ensure Rank 0 setup_time is used or generated consistently
    # generating it here ONCE before any DDP spawn is safest
    args.setup_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    args.ex_name = time.strftime('%m%d_%H%M%S_') + args.ex_name
    print('>'*35 + ' training ' + '<'*35)
    exp = BaseExperiment(args)
    rank, _ = get_dist_info()
    exp.train()

    if args.test:
        if rank == 0:
            print('>'*35 + ' testing  ' + '<'*35)
        exp.test()
