# test.py

from lpr import LPR

def main() -> None:
    """Tests the program."""

    for file in ["car.jpg", "car.png"]:
        lpr = LPR(source=file)

        print(lpr.read_lp_from_image())

        lpr.non_thread_visualization(delay=5)
        lpr.save_visualized_results(
            destination=f"detected_{file}"
        )
    # end for
# end main

if __name__ == "__main__":
    main()
# end if