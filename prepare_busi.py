import argparse

from ba_lmunet.dataset import prepare_busi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = prepare_busi(args.root, args.size, args.folds, args.seed)
    print(result)


if __name__ == "__main__":
    main()

