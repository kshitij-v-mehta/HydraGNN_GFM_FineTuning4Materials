from hydragnn.utils.datasets.pickledataset import SimplePickleWriter


def _write_adios(fname, modelname, trainset, valset, testset, comm, deg):
    from hydragnn.utils.datasets.adiosdataset import AdiosWriter

    adwriter = AdiosWriter(fname, comm)
    adwriter.add("trainset", trainset)
    adwriter.add("valset", valset)
    adwriter.add("testset", testset)
    # adwriter.add_global("minmax_node_feature", total.minmax_node_feature)
    # adwriter.add_global("minmax_graph_feature", total.minmax_graph_feature)
    adwriter.add_global("pna_deg", deg)
    adwriter.save()


def _write_pickle(trainset, valset, testset, basedir, attrs):
    SimplePickleWriter(
        trainset,
        basedir,
        "trainset",
        # minmax_node_feature=total.minmax_node_feature,
        # minmax_graph_feature=total.minmax_graph_feature,
        use_subdir=True,
        attrs=attrs,
    )
    SimplePickleWriter(
        valset,
        basedir,
        "valset",
        # minmax_node_feature=total.minmax_node_feature,
        # minmax_graph_feature=total.minmax_graph_feature,
        use_subdir=True,
    )
    SimplePickleWriter(
        testset,
        basedir,
        "testset",
        # minmax_node_feature=total.minmax_node_feature,
        # minmax_graph_feature=total.minmax_graph_feature,
        use_subdir=True,
    )


def save_dataset_to_file(format, modelname, basedir, trainset, valset, testset, comm, deg):
    if format == "adios":
        fname = f"./dataset/{modelname}.bp"
        _write_adios(fname, modelname, trainset, valset, testset, comm, deg)

    ## pickle
    elif format == "pickle":
        _write_pickle(trainset, valset, testset, basedir, {'pna_deg': deg})
