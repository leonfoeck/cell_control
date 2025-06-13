import pandapower.plotting.plotly as plotly
import pandapower as pp
import simbench




def plot_network_plotly(net, title):
    """
    Plot a pandapower network using Plotly with custom markers for loads and sgens.

    Parameters:
    - net: pandapower network to plot.
    - title: Title of the plot.
    """
    # Set scaling factors
    net.load.scaling = 1
    net.sgen.scaling = 1

    # Create marker traces for sgen and load
    marker_trace_sgen = plotly.create_weighted_marker_trace(
        net, "sgen", column_to_plot="p_mw", marker_scaling=10000,
        color="green", patch_type="circle"
    )
    marker_trace_load = plotly.create_weighted_marker_trace(
        net, "load", column_to_plot="p_mw", marker_scaling=100, scale_marker_size=[0.1, 0.2, 0.3, 0.4, 0.5],
        color="red", patch_type="circle"
    )



    # Flatten the traces if necessary
    additional_traces = []
    for trace in [marker_trace_sgen]:
        if isinstance(trace, list):
            additional_traces.extend(trace)
        else:
            additional_traces.append(trace)

    # Create the plot
    fig = plotly.simple_plotly(net, bus_size=5, additional_traces=additional_traces, filename=title + ".html",
                               auto_open=True)

    # Update the layout
    fig.update_layout(title_text=title)


def main():
    """
    Main function to load and visualize power networks using pandapower and Plotly.
    """


    # Load SimBench network
    simbench_grid_code = "1-MV-urban--2-no_sw"
    net_simbench = simbench.get_simbench_net(simbench_grid_code)

    plotly.simple_plotly(net_simbench)

    # Plot SimBench network
    #plot_network_plotly(net_simbench, f"SimBench Grid_{simbench_grid_code}")

    # Load Cigre network
    net_cigre = pp.networks.create_cigre_network_mv(with_der="all")

    #plotly.simple_plotly(net_cigre)

    # Plot Cigre network
    plot_network_plotly(net_cigre, "Cigre MV Network with DER")



if __name__ == "__main__":
    main()
