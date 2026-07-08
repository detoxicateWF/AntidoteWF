import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--msteps', type=int, default=400, help='Maximization steps on forget set for SCRUB')
    parser.add_argument('--SSDdampening', type=float, default=1.0, help='SSD: lambda aka dampening constant, lower leads to more forgetting')
    parser.add_argument('--SSDselectwt', type=float, default=10.0, help='SSD: alpha aka selection weight, lower leads to more forgetting')
    parser.add_argument('--rsteps', type=int, default=800, help='InfRe when to stop retain set gradient descent')
    parser.add_argument('--ascLRscale', type=float, default=1.0, help='AL/InfRe: scaling of lr to use for gradient ascent')

    parser.add_argument('--batch_size', type=int, default=512, help='input batch size for training (default: 128)')
    parser.add_argument('--pretrain_iters', type=int, default=7500, help='number of epochs to train (default: 31)')
    parser.add_argument('--unlearn_iters', type=int, default=7500, help='number of epochs to train (default: 31)')
    parser.add_argument('--unlearn_lr', type=float, default=0.025, help='learning rate (default: 0.025)')
    parser.add_argument('--pretrain_lr', type=float, default=0.025, help='learning rate (default: 0.025)')
    parser.add_argument('--wd', type=float, default=0.0005, help='learning rate (default: 0.01)')

    parser.add_argument('--dataset', type=str, default='tor100w2500tr', choices=['tor100w2500tr', 'toropen200w2000tr', 'tor200w2500tr', 'tor900w2500tr', 'toropen400000w', 'CW', 'tor500w2500tr'])
    parser.add_argument('--model', type=str, default='mlp4features', choices=['vitb16', 'mlp4features'])
    parser.add_argument('--dataset_method', type=str, default='poisoning', choices=['poisoning'])

    parser.add_argument('--num_classes', type=int, default=100, choices=[2, 10, 100, 200, 500, 900, 5000, 20000], help='Number of Classes')
    parser.add_argument('--forget_set_size', type=int, default=2500, help='Number of samples to be manipulated')
    parser.add_argument('--patch_size', type=int, default=22, help='Creates a patch of size patch_size x patch_size for poisoning at bottom right corner of image')
    parser.add_argument('--deletion_size', type=int, default=None, help='Number of samples to be deleted')
    parser.add_argument('--num_known', type=int, default=250, help='Number of samples to be known')

    parser.add_argument('--data_dir', type=str, default='../data/')
    parser.add_argument('--save_dir', type=str, default='/working/logs/')
    parser.add_argument('--exp_name', type=str, default='AntidoteWF')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    return args