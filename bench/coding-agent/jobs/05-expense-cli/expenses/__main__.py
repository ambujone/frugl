import sys

from .report import by_category, read, table


def main(args):
    print(table(by_category(read(args[0]))))


if __name__ == "__main__":
    main(sys.argv[1:])
