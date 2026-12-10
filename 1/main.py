def count_islands(m: int, n: int, inputs: list[list[int]]) -> int:
    result = 0
    visited = [[False] * n for _ in range(m)]

    def check_neighbours(r: int, c: int) -> None:
        visited[r][c] = True
        stack = [(r, c)]

        while stack:
            r, c = stack.pop()

            # up
            if r > 0 and inputs[r - 1][c] == 1 and not visited[r - 1][c]:
                visited[r - 1][c] = True
                stack.append((r - 1, c))

            # down
            if r < m - 1 and inputs[r + 1][c] == 1 and not visited[r + 1][c]:
                visited[r + 1][c] = True
                stack.append((r + 1, c))

            # left
            if c > 0 and inputs[r][c - 1] == 1 and not visited[r][c - 1]:
                visited[r][c - 1] = True
                stack.append((r, c - 1))

            # right
            if c < n - 1 and inputs[r][c + 1] == 1 and not visited[r][c + 1]:
                visited[r][c + 1] = True
                stack.append((r, c + 1))

    for row in range(m):
        for col in range(n):
            if not visited[row][col]:
                if inputs[row][col] == 1:
                    result += 1
                    check_neighbours(row, col)

    return result


print(count_islands(m=3, n=3, inputs=[[0, 1, 0],
                                      [0, 0, 0],
                                      [0, 1, 1]]))  # expected: 2

print(count_islands(m=3, n=4, inputs=[[0, 0, 0, 1],
                                      [0, 0, 1, 0],
                                      [0, 1, 0, 0]]))  # expected: 3

print(count_islands(m=3, n=4, inputs=[[0, 0, 0, 1],
                                      [0, 0, 1, 1],
                                      [0, 1, 0, 1]]))  # expected: 2

# one big island: too deep for a recursive solution
print(count_islands(m=100, n=100, inputs=[[1] * 100 for _ in range(100)]))  # expected: 1
