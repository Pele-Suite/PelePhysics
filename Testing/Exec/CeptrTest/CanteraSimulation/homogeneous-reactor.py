"""Run a homogeneous reactor in Cantera."""
import argparse
import csv

import cantera as ct


def main():
    """Run the reactor."""
    parser = argparse.ArgumentParser(description="Cantera homogeneous reactor")
    parser.add_argument("-f", "--fname", help="Mechanism file", type=str, required=True)
    args = parser.parse_args()

    mechanism = ct.Solution(args.fname)
    mechanism.TPX = 600.0, 5 * ct.one_atm, "H2:0.0,O2:0.7,NC12H26:0.3"
    mechanism.transport_model = "Mix"
    # r = ct.IdealGasConstPressureReactor(mechanism)
    r = ct.IdealGasReactor(mechanism)
    sim = ct.ReactorNet([r])
    time = 0.0
    states = ct.SolutionArray(mechanism, extra=["t"])
    dt = 10
    ndt = 1000

    mechanism()

    lst = [
        {
            "time": time,
            "temperature": mechanism.T,
            "density": mechanism.density,
            "viscosity": mechanism.viscosity,
        }
    ]
    for _n in range(ndt):
        time += dt / ndt
        sim.advance(time)
        states.append(r.thermo.state, t=time * 1e3)
        lst.append(
            {
                "time": time,
                "temperature": r.T,
                "density": states[-1].density,
                "viscosity": states[-1].viscosity,
            }
        )

    # Write result to file
    oname = "results.txt"
    with open(oname, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lst[0]))
        writer.writeheader()
        writer.writerows(lst)


if __name__ == "__main__":
    main()
