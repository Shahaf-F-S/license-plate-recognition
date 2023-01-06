# test.py

from lpr import LPR

def main() -> None:
    """Tests the program."""

    lpr = LPR(source="car.jpg")

    print(lpr.read_lp_from_image())

    lpr.visualize_results()
    lpr.save_visualized_results(
        destination="detected_car.jpg"
    )
# end main

if __name__ == "__main__":
    main()
# end if