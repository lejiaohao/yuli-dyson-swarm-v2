# Yuli Dyson Swarm System

**MegastructureCourier**

[Chinese edition](README_zh.md) · [Read the paper (PDF)](paper/main.pdf) · [Explore the 3D models](results/visualization/README.md)

On the Kardashev scale, a Type II civilisation uses power comparable to the luminosity of a star. How could such a civilisation collect and transmit energy on that scale? What would it take to keep interplanetary factories, relay stations and lightsails bound for deep space supplied with power?

**Yuli explores how a Dyson swarm could deliver stellar-scale power by laser.** Using the Sun as a reference, we model a swarm of independently orbiting installations. We follow the light from the collector mirrors to the downstream receiver, calculating the power transmitted, waste heat generated and equipment required at each stage. We can also work backwards from a power target and a service life to estimate the performance required of the mirrors, solar cells, lasers and radiators.

The name *Yuli* (`鱼丽`) comes from an ancient Chinese formation `鱼丽之阵`. The staggered arrangement of clusters in neighbouring orbits recalls a shoal of fish, with rows of mirror slats like overlapping scales.

## Why separate collection from conversion?

Moving closer to the Sun increases the power incident on each square metre of mirror. This reduces the collector area needed to intercept a given amount of sunlight. The area required to reject a given heat load, however, stays the same at a fixed temperature and under the same radiative conditions.

In the Yuli design, **reflector clusters close to the Sun** use rows of tilted mirrors to redirect sunlight. **Receiver fields farther out** collect the overlapping beams. Photovoltaic arrays supply electricity to lasers that transmit power to users. The outer orbits offer more room for radiators.

The Sun appears large in the sky at the inner mirrors. Rays from opposite edges of the solar disc leave a flat mirror in different directions, so the reflected light spreads over a wider area as it travels. Moving the receivers farther out therefore raises a design question. How much room for cooling does the network gain, and how much additional receiver area does it need?

![An inner mirror array, its rear truss and an outer conversion unit](results/visualization/Yuli_Model_Atlas.jpg)

## How could the swarm stay in service?

Even a mirror that absorbs very little sunlight recoils when it redirects light. A steady radial force can be accommodated in the orbital design. Pairs of mirrors on a common support can cancel part of the sideways recoil. When a cluster needs additional inward thrust, it can expel propellant outwards. The cluster then needs storage, resupply and power to accelerate the propellant.

Mirror absorptance, conversion efficiency and cooling capacity change as the equipment ages. The model follows the temperatures and output of a single set of hardware to estimate how long it can meet the power target. Keeping the whole network in service also requires repairs and replacements. We consider extracting material and propellant from the star, a process known as *star lifting*, and estimate both the cumulative mass withdrawn and the energy required for extraction and transport.

You can vary material properties and ageing rates to find which constraint limits service life first. The calculated waste heat and radiator temperatures also provide a starting point for estimating the infrared signature of such a network.

## Explore the models and reproduce a calculation

See the [3D model guide](results/visualization/README.md) for the reflector assembly, conversion unit and orbital layout.

| Directory | Contents |
| --- | --- |
| [code](code/) | Ray tracing, energy conversion, thermal balance, ageing, material supply, 3D model generation and tests |
| [rawdata](rawdata/) | [Model inputs](rawdata/configs/) and reference data for optical checks |
| [results](results/) | [Parameter register](results/parameter_register.csv), baseline calculations, parameter surveys, [plots](results/figures/) and [3D models](results/visualization/) |
| [paper](paper/) | [English preprint](paper/main.pdf) |

With Python 3.10 or later, run the following commands from the repository root. The example writes to `results/custom/` so you can compare the output with the supplied results.

```bash
python3 -m pip install -r code/requirements.txt
python3 code/scientific/model.py --config rawdata/configs/baseline_565.json --out results/custom --step-years 0.5
```

## Licences

The [software](code/LICENSE.md), including the scientific models and visualisation tools, is available under MIT. The paper, documentation, configurations, supplied datasets, figures and 3D models use [CC BY-NC-SA 4.0](LICENSE.md). See the [licence guide](LICENSE.md) for the scope of each licence and [CITATION.cff](CITATION.cff) for citation details.

## Declaration

The scientific assumptions and engineering concepts in this project are based on published scientific literature and other publicly available sources, and the project contains no classified information. The project aims to advance the long-term development of human and posthuman civilisations by exploring the construction of megastructures and other engineering possibilities for the far future and fostering scholarly discussion of these ideas. Astronomical observations published to date provide no evidence that human civilisation has realised such concepts.
