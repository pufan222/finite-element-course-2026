import itertools
import numpy as np
from .reference_elements import ReferenceInterval, ReferenceTriangle

np.seterr(invalid="ignore", divide="ignore")


def lagrange_points(cell, degree):
    """Construct the locations of the equispaced Lagrange nodes on cell.

    :param cell: the :class:`~.reference_elements.ReferenceCell`
    :param degree: the degree of polynomials for which to construct nodes.

    :returns: a rank 2 :class:`~numpy.array` whose rows are the
        coordinates of the nodes.

    The implementation of this function is left as an :ref:`exercise
    <ex-lagrange-points>`.

    """

    if degree == 0:
        return np.full((1, cell.dim), 1.0 / (cell.dim + 1), dtype=np.double)

    vert_indices = [(0,) * cell.dim] + [
        tuple(degree if j == i else 0 for j in range(cell.dim))
        for i in range(cell.dim)
    ]
    vert_set = set(vert_indices)
    other_indices = [
        idx
        for idx in itertools.product(range(degree + 1), repeat=cell.dim)
        if sum(idx) <= degree and idx not in vert_set
    ]

    return np.array(
        [[x / degree for x in idx] for idx in vert_indices + other_indices],
        dtype=np.double,
    )


def vandermonde_matrix(cell, degree, points, grad=False):
    """Construct the generalised Vandermonde matrix for polynomials of the
    specified degree on the cell provided.

    :param cell: the :class:`~.reference_elements.ReferenceCell`
    :param degree: the degree of polynomials for which to construct the matrix.
    :param points: a list of coordinate tuples corresponding to the points.
    :param grad: whether to evaluate the Vandermonde matrix or its gradient.

    :returns: the generalised :ref:`Vandermonde matrix <sec-vandermonde>`

    The implementation of this function is left as an :ref:`exercise
    <ex-vandermonde>`.
    """

    points = np.asarray(points, dtype=np.double)
    npoints = points.shape[0]

    if cell is ReferenceInterval:
        x = points[:, 0]
        if not grad:
            return np.array(
                [x**d for d in range(degree + 1)], dtype=np.double
            ).T
        V = np.zeros((npoints, degree + 1, 1), dtype=np.double)
        for d in range(1, degree + 1):
            V[:, d, 0] = d * (x ** (d - 1))
        return V

    if cell is ReferenceTriangle:
        x = points[:, 0]
        y = points[:, 1]
        if not grad:
            cols = [
                (x ** (d - p)) * (y**p)
                for d in range(degree + 1)
                for p in range(d + 1)
            ]
            return np.array(cols, dtype=np.double).T
        nmonomials = (degree + 1) * (degree + 2) // 2
        V = np.zeros((npoints, nmonomials, 2), dtype=np.double)
        col = 0
        for d in range(degree + 1):
            for p in range(d + 1):
                if d - p > 0:
                    V[:, col, 0] = (d - p) * (x ** (d - p - 1)) * (y**p)
                if p > 0:
                    V[:, col, 1] = p * (x ** (d - p)) * (y ** (p - 1))
                col += 1
        return V

    raise ValueError("Unknown reference cell: %s" % cell)


class FiniteElement(object):
    def __init__(self, cell, degree, nodes, entity_nodes=None):
        """A finite element defined over cell.

        :param cell: the :class:`~.reference_elements.ReferenceCell`
            over which the element is defined.
        :param degree: the
            polynomial degree of the element. We assume the element
            spans the complete polynomial space.
        :param nodes: a list of coordinate tuples corresponding to
            point evaluation node locations on the element.
        :param entity_nodes: a dictionary of dictionaries such that
            entity_nodes[d][i] is the list of nodes associated with
            entity `(d, i)` of dimension `d` and index `i`.

        Most of the implementation of this class is left as exercises.
        """

        #: The :class:`~.reference_elements.ReferenceCell`
        #: over which the element is defined.
        self.cell = cell
        #: The polynomial degree of the element. We assume the element
        #: spans the complete polynomial space.
        self.degree = degree
        #: The list of coordinate tuples corresponding to the nodes of
        #: the element.
        self.nodes = np.asarray(nodes, dtype=np.double)
        #: A dictionary of dictionaries such that ``entity_nodes[d][i]``
        #: is the list of nodes associated with entity `(d, i)`.
        self.entity_nodes = entity_nodes

        if entity_nodes:
            #: ``nodes_per_entity[d]`` is the number of nodes
            #: associated with an entity of dimension d.
            self.nodes_per_entity = np.array(
                [len(entity_nodes[d][0]) for d in range(cell.dim + 1)]
            )

        self.basis_coefs = np.linalg.inv(
            vandermonde_matrix(cell, degree, self.nodes)
        )

        #: The number of nodes in this element.
        self.node_count = self.nodes.shape[0]

    def tabulate(self, points, grad=False):
        """Evaluate the basis functions of this finite element at the points
        provided.

        :param points: a list of coordinate tuples at which to
            tabulate the basis.
        :param grad: whether to return the tabulation of the basis or the
            tabulation of the gradient of the basis.

        :result: an array containing the value of each basis function
            at each point. If `grad` is `True`, the gradient vector of
            each basis vector at each point is returned as a rank 3
            array. The shape of the array is (points, nodes) if
            ``grad`` is ``False`` and (points, nodes, dim) if ``grad``
            is ``True``.

        The implementation of this method is left as an :ref:`exercise
        <ex-tabulate>`.

        """

        V = vandermonde_matrix(self.cell, self.degree, points, grad=grad)
        if not grad:
            return np.dot(V, self.basis_coefs)
        return np.einsum("ijk,jl->ilk", V, self.basis_coefs)

    def interpolate(self, fn):
        """Interpolate fn onto this finite element by evaluating it
        at each of the nodes.

        :param fn: A function ``fn(X)`` which takes a coordinate
           vector and returns a scalar value.

        :returns: A vector containing the value of ``fn`` at each node
           of this element.

        The implementation of this method is left as an :ref:`exercise
        <ex-interpolate>`.

        """

        return np.array([fn(x) for x in self.nodes], dtype=np.double)

    def __repr__(self):
        return "%s(%s, %s)" % (self.__class__.__name__, self.cell, self.degree)


class LagrangeElement(FiniteElement):
    def __init__(self, cell, degree):
        """An equispaced Lagrange finite element.

        :param cell: the :class:`~.reference_elements.ReferenceCell`
            over which the element is defined.
        :param degree: the
            polynomial degree of the element. We assume the element
            spans the complete polynomial space.

        The implementation of this class is left as an :ref:`exercise
        <ex-lagrange-element>`.
        """

        nodes = lagrange_points(cell, degree)
        # Use lagrange_points to obtain the set of nodes.  Once you
        # have obtained nodes, the following line will call the
        # __init__ method on the FiniteElement class to set up the
        # basis coefficients.
        super(LagrangeElement, self).__init__(cell, degree, nodes)
